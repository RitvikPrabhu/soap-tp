"""FP32 tensor-parallel SOAP: optimizer step and PyTorch integration.

Read soap_step first. The preconditioner lives in bootstrap.py; matrix
ownership and communication live in distributed.py.
"""
import torch
import torch.distributed as dist

from . import bootstrap as blocked_qr
from . import distributed as ordinary
from . import distributed as fp32
from .bootstrap import (TPBootstrap, refresh_rotation, refresh_qr,
                        owner_product, permute_state, tp_indices, _tuned_blocks,
                        indices, interval)
from .distributed import (TPRotation, panels, install_rotation, native_moment)

# Legacy helper imports retained for existing development tools.
_install_rotation = install_rotation
_native_moment = native_moment
_refresh_rotation = refresh_rotation

@torch.no_grad()
def soap_step(param, gradient, state, *, bootstrap, rotation_width=512,
              lr=.003, betas=(.95, .95), eps=1e-8, weight_decay=.01,
              shampoo_beta=.95, correct_bias=True, refresh_interval=10,
              boundaries=False, rank_ceiling=None,
              skip_redundant_momentum_rotation=False, shared_gradient_panels=False,
              shared_basis_panels=False, defer_gram_redistribution=False,
              batch_collectives=False, shape_aware_rotation=False, _middle=None):
    """Update one FP32 TP shard using an already prepared gradient.

    Persistent Adam moments live in `state`. Distributed Gram statistics,
    TP eigenbases, rotation buffers, and coefficient caches live in `bootstrap`.
    The first gradient initializes bases but does not update the parameter.
    """

    # PyTorch stores only the local Adam state; bootstrap owns runtime resources.
    if not state:
        state.update(
            step=0,
            M=torch.zeros_like(param),
            V=torch.zeros_like(param),
        )

    coef = fp32.coefficients(
        bootstrap.scalar_cache, param, lr, betas, eps, weight_decay
    )
    rotation = bootstrap.rotation

    # First gradient initializes the bases without updating weights.
    if rotation is None:
        bootstrap.run(gradient, beta=shampoo_beta, rank_ceiling=rank_ceiling)

        flags = dict(skip_redundant_momentum_rotation=skip_redundant_momentum_rotation,
                     shared_gradient_panels=shared_gradient_panels,
                     shared_basis_panels=shared_basis_panels,
                     defer_gram_redistribution=defer_gram_redistribution,
                     batch_collectives=batch_collectives,
                     shape_aware_rotation=shape_aware_rotation)
        install_rotation(bootstrap, state, rotation_width, flags)
        return

    # 1. Optionally compute the Grams and first rotation product together.
    middle = _middle
    if middle is None and rotation.shared_gradient:
        middle = rotation.gradient_middle(gradient, shampoo_beta)
    # 2. Adam in rotated coordinates (possibly one completed panel at a time).
    if rotation.shared_basis:
        state['step'] += 1
        u, z, c, denominator, sqrt_variance = rotation.fused_update(
            gradient, state, coef, middle, boundaries)
        variance_after_adam = state['V']
        step_size = fp32.step_size(coef, state['step'], correct_bias)
    else:
        z = (rotation.rotate(gradient, 'forward') if middle is None
             else rotation.forward_from_middle(middle))
        state['step'] += 1
        c, denominator, sqrt_variance = fp32.adam_update(
            state['M'], state['V'], z, coef, boundaries)
        variance_after_adam = state['V']
        step_size = fp32.step_size(coef, state['step'], correct_bias)
        u = rotation.rotate(c, 'reverse')

    # 3. Apply the update in native Megatron ownership.
    param.addcmul_(u, -step_size, value=1)
    predecay_weight = param.detach().clone() if boundaries else None
    if weight_decay > 0:
        param.addcmul_(param, coef['decay'], value=1)

    # 4. Preserve the first moment across a change of coordinates. On
    # non-refresh steps the optional exact-arithmetic shortcut is identity.
    refresh = bool(refresh_interval and state['step'] % refresh_interval == 0)
    round_trip = refresh or not skip_redundant_momentum_rotation
    moment_after_adam = state['M']
    native_m = rotation.rotate(state['M'], 'reverse') if round_trip or boundaries else None

    # 5. Update the Grams exactly once; shared-gradient mode already did so.
    if middle is None:
        bootstrap.form_grams(gradient, beta=shampoo_beta)
    if refresh:
        refresh_rotation(bootstrap, state)

    # 6. Re-express momentum only when required by the selected path.
    if round_trip:
        state['M'] = rotation.rotate(native_m, 'forward')

    if boundaries:
        def native(x):
            return native_moment(bootstrap, x)
        return dict(
            Z=native(z), M_adam=native(moment_after_adam), V=native(state['V']),
            C=native(c), U=u, M_native=native_m, M=native(state['M']),
            W=param, step_size=step_size, V_a=native(variance_after_adam),
            sqrt_V=native(sqrt_variance), denominator=native(denominator),
            W_predecay=predecay_weight
        )


def _prepare_ordinary(opt, group):
    """Run the original Gram and first projection kernels once per matrix.

    Eligible groups use two shared producer streams and one collective guard.
    All ranks must agree on layouts, optimizer steps and parameter order, as
    for the original step. Initialization and refresh keep their own guards.
    """
    params = group['params']
    interval = group['refresh_interval']
    if not params or not interval or len(set(params)) != len(params):
        return {}
    for p in params:
        b = opt._bootstraps.get(p)
        state = opt.state.get(p)
        if (b is None or b.rotation is None or not b.rotation.shared_gradient
                or not state or (state['step'] + 1) % interval == 0):
            return {}
        if p.grad is None or p.grad.dtype != torch.float32:
            raise RuntimeError("TP-SOAP requires FP32 gradients for every shard")

    middles, ready, grams = {}, [], []
    for p in params:
        b = opt._bootstraps[p]
        rot = b.rotation
        h = torch.zeros_like(rot._logical(p.grad))
        middles[p] = h
        def consume(start, stop, packet, h=h, basis=rot.A):
            h.addmm_(basis[start:stop].T, packet)
        events = b._start_grams(p.grad, group['shampoo_beta'], defer=True,
                                panel_consumer=consume)
        ready.extend(events)
        grams.extend(b.grams)

    stream = torch.cuda.current_stream(params[0].device)
    for event in ready:
        stream.wait_event(event)
    ok = torch.stack([torch.isfinite(g).all() for g in grams]).all().to(torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise ValueError("Nonfinite Gram values. Reload state before retrying.")
    return middles


# --- PyTorch optimizer interface and rank-local checkpoints -----------

class DistributedSOAP(torch.optim.Optimizer):
    """FP32 SOAP for row- and column-sharded TP matrices.

    `self.state[p]` owns Adam moments/step; `self._bootstraps[p]` owns
    Gram statistics, eigenbases, and the reusable rotation executor.
    layouts[param] = (global_shape, axis), with axis 0 or 1.
    Torch WORLD and MPI ranks must match, including parameter order.
    Checkpoints are rank-local; save model weights separately.

    group_ordinary shares the Gram check across a parameter group. With the
    shared panels, native Gram and momentum shortcut enabled, ordinary_batch_size
    also batches compatible layers within that group. Use the same settings
    and parameter order on every rank, including on restart.
    """

    def __init__(
        self, params, *, layouts, elpa_library=None, mpi_comm=None,
        tp_group=None, lr=.003, betas=(.95, .95), eps=1e-8,
        weight_decay=.01, shampoo_beta=.95, correct_bias=True,
        refresh_interval=10, rotation_width=512, block_size=None,
        process_grid=None, precision='fp32',
        rank_reduction=True, coupled_gram=True,
        fuse_sketch_probes=True, wide_completion=True,
        pipeline_recovery=True, overlap_gram_eigensolve=True,
        optimize_validation=True, completion_width=512, recovery_width=512,
        skip_redundant_momentum_rotation=True, shared_gradient_panels=True,
        shared_basis_panels=True, defer_gram_redistribution=True,
        batch_collectives=True, shape_aware_rotation=True,
        direct_init=True, group_ordinary=False, ordinary_batch_size=1,
        row_built_q=True, direct_permutation=True, overlap_q=True
    ):
        # Require matching Torch and MPI ranks.
        if not dist.is_initialized():
            raise ValueError("Initialize Torch distributed first")

        if tp_group is not None and tp_group is not dist.group.WORLD:
            raise ValueError("Only Torch WORLD is supported")

        if type(ordinary_batch_size) is not int or ordinary_batch_size < 1:
            raise ValueError("ordinary_batch_size must be a positive integer")
        self.ordinary_batch_size = ordinary_batch_size
        self.group_ordinary = group_ordinary
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()

        if self.world not in (2, 4, 8):
            raise ValueError("TP-SOAP requires 2, 4, or 8 ranks")

        if mpi_comm is None or (
            mpi_comm.rank, mpi_comm.size
        ) != (self.rank, self.world):
            raise ValueError("Torch and MPI ranks must match")

        if precision != 'fp32':
            raise ValueError("TP-SOAP requires FP32")

        if blocked_qr.panel_library is None:
            raise RuntimeError("SOAP_BLOCKED_PANEL_LIBRARY is required")

        # Store distributed configuration.
        self.comm = mpi_comm
        self.library = elpa_library
        self.layouts = {
            p: (tuple(shape), axis)
            for p, (shape, axis) in layouts.items()
        }

        # Initialize the PyTorch optimizer.
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            shampoo_beta=shampoo_beta,
            correct_bias=correct_bias,
            refresh_interval=refresh_interval,
            rotation_width=rotation_width,
            block_size=block_size,
            process_grid=process_grid,
            precision=precision,
            rank_reduction=rank_reduction,
            coupled_gram=coupled_gram,
            fuse_sketch_probes=fuse_sketch_probes,
            wide_completion=wide_completion,
            pipeline_recovery=pipeline_recovery,
            overlap_gram_eigensolve=overlap_gram_eigensolve,
            optimize_validation=optimize_validation,
            completion_width=completion_width,
            recovery_width=recovery_width,
            skip_redundant_momentum_rotation=skip_redundant_momentum_rotation,
            shared_gradient_panels=shared_gradient_panels,
            shared_basis_panels=shared_basis_panels,
            defer_gram_redistribution=defer_gram_redistribution,
            batch_collectives=batch_collectives,
            shape_aware_rotation=shape_aware_rotation
        )
        super().__init__(params, defaults)

        parameters = [
            p
            for group in self.param_groups
            for p in group['params']
        ]

        if not parameters or set(parameters) != set(self.layouts):
            raise ValueError("Every parameter needs a TP layout")

        if len({p.device for p in parameters}) != 1:
            raise ValueError("Parameters must share one GPU")

        # Validate once, not on every optimization step.
        for group in self.param_groups:
            if group['precision'] != 'fp32':
                raise ValueError("Only FP32 parameter groups supported")

            if (
                group['lr'] < 0
                or group['eps'] < 0
                or group['weight_decay'] < 0
                or any(not 0 <= b < 1 for b in group['betas'])
                or not 0 <= group['shampoo_beta'] < 1
                or group['refresh_interval'] < 1
            ):
                raise ValueError("Invalid SOAP hyperparameters")

            for p in group['params']:
                shape, axis = self.layouts[p]

                if len(shape) != 2 or axis not in (0, 1):
                    raise ValueError(
                        "Only row/column-sharded matrices supported"
                    )

                if not p.is_cuda or p.dtype != torch.float32:
                    raise ValueError("Expected FP32 GPU matrix")

                lo, hi = interval(shape[axis], self.rank, self.world)
                expected = list(shape)
                expected[axis] = hi - lo

                if list(p.shape) != expected:
                    raise ValueError(
                        f"Expected local shape {expected}, got {list(p.shape)}"
                    )

                if not 0 < group['rotation_width'] < min(shape):
                    raise ValueError("Invalid rotation width")

        # Persistent SOAP bootstrap state.
        self._bootstraps = {}
        self._ordinary_groups = {}
        self._init_plans = {} if direct_init else None
        self.row_built_q = row_built_q
        self.direct_permutation = direct_permutation
        self.overlap_q = overlap_q

        # GPU streams for overlapping panel operations.
        device = parameters[0].device
        self._streams = [
            torch.cuda.Stream(device=device),
            torch.cuda.Stream(device=device)
        ]

        # Independent communication groups for pipelining.
        ranks = list(range(self.world))
        self._groups = [
            dist.new_group(ranks)
            for _ in range(2)
        ]


    def _bootstrap(self, p, group):
        shape, axis = self.layouts[p]
        block = group['block_size'] or (
            min(512, min(shape)//4) if _tuned_blocks(shape, self.world, group['process_grid'])
            else 32 if min(shape) >= 128 else 8)
        b = TPBootstrap(
            shape, axis, self.library, self.comm, block,
            group['process_grid'], torch.float32, solver=1,
            groups=self._groups, precision=group['precision'],
            streams=self._streams,
            rank_reduction=group.get('rank_reduction', False),
            coupled_gram=group.get('coupled_gram', False),
            fuse_sketch_probes=group.get('fuse_sketch_probes', False),
            wide_completion=group.get('wide_completion', False),
            pipeline_recovery=group.get('pipeline_recovery', False),
            overlap_gram_eigensolve=group.get('overlap_gram_eigensolve', False),
            optimize_validation=group.get('optimize_validation', False),
            completion_width=group.get('completion_width', 512),
            recovery_width=group.get('recovery_width', 512)
        )

        if (self._init_plans is not None and group['defer_gram_redistribution']
                and ordinary.layout_spec(shape, axis, b.grid, group) == ((1, 1), axis)):
            # The optimizer fixes the rank and the two Gram producer streams.
            key = (p.device, shape, axis, block, tuple(b.grid))
            b._gram_indices, b._bc_index_cache, b._delivery_plans = self._init_plans.setdefault(key, ({}, {}, {}))
        b.row_built_q = getattr(self, 'row_built_q', False)
        b.direct_permutation = getattr(self, 'direct_permutation', False)
        b.overlap_q = getattr(self, 'overlap_q', False)
        b._ordinary_groups = self._ordinary_groups
        b._owns_ordinary_groups = False
        self._bootstraps[p] = b
        return b

    @torch.no_grad()
    def step(self, *, rank_ceilings=None):
        """Optional parameter -> verified initial-gradient rank ceiling mapping.

        The adapter must supply the bound on every rank consistently. No token
        count is inferred from TP shard dimensions or from a gradient's values.
        """
        for group in self.param_groups:
            kwargs = {k: group[k] for k in (
                'lr', 'betas', 'eps', 'weight_decay',
                'shampoo_beta', 'correct_bias',
                'refresh_interval', 'rotation_width'
            )}
            kwargs.update(ordinary.options(group))

            self.last_batched_ordinary = 0
            prepared = {}
            if getattr(self, 'group_ordinary', False):
                layers = getattr(self, 'ordinary_batch_size', 1)
                if layers > 1:
                    from . import layer_batches
                    if layer_batches.run(self, group, layers):
                        self.last_batched_ordinary = self.last_prepared_ordinary = len(group['params'])
                        continue
                prepared = _prepare_ordinary(self, group)
            self.last_prepared_ordinary = len(prepared)

            for p in group['params']:
                g = p.grad
                if g is None or g.dtype != torch.float32:
                    raise RuntimeError("TP-SOAP requires FP32 gradients for every shard")

                bootstrap = self._bootstraps.get(p)
                if bootstrap is None:
                    bootstrap = self._bootstrap(p, group)

                ceiling = (None if rank_ceilings is None or bootstrap.rotation is not None
                           else rank_ceilings.get(p))
                soap_step(p, g, self.state[p], bootstrap=bootstrap,
                          rank_ceiling=ceiling, _middle=prepared.pop(p, None), **kwargs)

    def state_dict(self):
        packed = super().state_dict()

        parameters = [p for group in self.param_groups for p in group['params']]
        ids = [p for group in packed['param_groups'] for p in group['params']]

        packed['soap_layout'] = dict(rank=self.rank, world=self.world,
                                    layouts=[self.layouts[p] for p in parameters])

        for p, index in zip(parameters, ids):
            if p not in self.state or not self.state[p]:
                continue

            state = self.state[p]
            # Do not serialize live MPI/ELPA handles, streams, events or rotations.
            # copy=True gives independent snapshots on CPU and GPU in one copy.
            local = dict(step=state['step'], M=state['M'].detach().to(device='cpu', copy=True),
                         V=state['V'].detach().to(device='cpu', copy=True))

            if p in self._bootstraps:
                b = self._bootstraps[p]
                local.update(block=b.block, grid=b.grid,
                             Q=[q.detach().to(device='cpu', copy=True) for q in b.state['Q']],
                             GG=[g.detach().to(device='cpu', copy=True) for g in b.grams])
                layouts = getattr(b, 'basis_layouts', (b.axis, b.axis))
                moment_layout = getattr(b, 'moment_layout', b.axis)
                if layouts != (b.axis, b.axis) or moment_layout != b.axis or b.native_gram:
                    local.update(basis_layouts=layouts, moment_layout=moment_layout,
                                 native_gram=b.native_gram)

            packed['state'][index] = local

        return packed

    @torch.no_grad()
    def load_state_dict(self, packed):
        parameters = [p for group in self.param_groups for p in group['params']]
        metadata = dict(rank=self.rank, world=self.world, layouts=[self.layouts[p] for p in parameters])
        if packed.get('soap_layout') != metadata:
            raise ValueError('Checkpoint ownership/layout or parameter order mismatch')

        if self.state or self._bootstraps:
            raise ValueError('Restore into a fresh optimizer')
        if any(group.get('precision') != 'fp32' for group in packed['param_groups']):
            raise ValueError('Checkpoint must explicitly select precision=fp32')

        ids = [p for group in packed['param_groups'] for p in group['params']]
        if len(ids) != len(parameters):
            raise ValueError('Checkpoint parameter count mismatch')

        saved_groups = [group for group in packed['param_groups'] for _ in group['params']]
        for p, index, group in zip(parameters, ids, saved_groups):
            saved = packed['state'].get(index)
            if not saved:
                continue

            if not isinstance(saved['step'], int) or saved['step'] < 0:
                raise ValueError('Invalid checkpoint step')
            shape, axis = self.layouts[p]
            grid, block = tuple(saved['grid']), saved['block']
            flags = ordinary.options(group)
            layouts, moment_layout = ordinary.layout_spec(shape, axis, grid, flags)
            if (tuple(saved.get('basis_layouts', (axis, axis))) != layouts
                    or saved.get('moment_layout', axis) != moment_layout
                    or saved.get('native_gram', False) != flags['defer_gram_redistribution']):
                raise ValueError('Checkpoint optimization/layout mismatch')
            expected = ordinary.local_shape(shape, moment_layout, self.world, grid, block, self.rank)
            if any(saved[k].dtype != torch.float32 or tuple(saved[k].shape) != expected for k in ('M', 'V')):
                raise ValueError('Checkpoint moments must match FP32 local ownership')
            if len(saved['Q']) != 2 or len(saved['GG']) != 2:
                raise ValueError('Checkpoint requires both full-factor local states')
            for side, n in enumerate(shape):
                q, gram = saved['Q'][side], saved['GG'][side]
                q_shape = ordinary.local_shape((n, n), layouts[side], self.world, grid, block, self.rank)
                g_layout = 0 if flags['defer_gram_redistribution'] and side == axis else 3
                g_shape = ordinary.local_shape((n, n), g_layout, self.world, grid, block, self.rank)
                if q.dtype != torch.float32 or tuple(q.shape) != q_shape:
                    raise ValueError('Checkpoint bases must match FP32 local ownership')
                if gram.dtype != torch.float32 or tuple(gram.shape) != g_shape:
                    raise ValueError('Checkpoint Grams must match FP32 local ownership')

        super().load_state_dict(dict(state=packed['state'], param_groups=packed['param_groups']))

        for group in self.param_groups:
            for p in group['params']:
                state = self.state.get(p)
                if not state or self.layouts[p][1] is None:
                    continue

                restored_group = (dict(group, block_size=state['block'])
                                  if group['block_size'] is None else group)

                b = self._bootstrap(p, restored_group)
                if state.pop('block') != b.block or tuple(state.pop('grid')) != b.grid:
                    raise ValueError('Checkpoint Gram block/grid mismatch')

                b.native_gram = state.pop('native_gram', False)
                state.pop('basis_layouts', None)
                state.pop('moment_layout', None)
                for side, value in enumerate(state.pop('GG')):
                    if b.native_gram and side == b.axis:
                        b.grams[side] = value
                    else:
                        b.grams[side].copy_(value)
                b.state['Q'] = state.pop('Q')
                install_rotation(b, state, group['rotation_width'], ordinary.options(group), restored=True)

    def close(self):
        for b in self._bootstraps.values():
            b.close()
        for groups in self._ordinary_groups.values():
            groups.close()
        for group in self._groups:
            dist.destroy_process_group(group)

