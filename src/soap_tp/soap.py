"""Tensor-parallel SOAP updates and the PyTorch optimizer interface."""
import torch
import torch.distributed as dist

from .bootstrap import TPBootstrap, indices, interval
from . import blocked_qr, fp32


def _tuned_blocks(shape, world, grid):
    return (world == 8 and (grid is None or tuple(grid) == (2, 4))
            and len(shape) == 2)


@torch.no_grad()
def soap_step(param, gradient, state, *, bootstrap, rotation_width=512,
              lr=.003, betas=(.95, .95), eps=1e-8, weight_decay=.01,
              shampoo_beta=.95, correct_bias=True, refresh_interval=10,
              boundaries=False, rank_ceiling=None):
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

        bootstrap.rotation = TPRotation(
            *bootstrap.state['Q'],
            bootstrap.shape, bootstrap.axis, rotation_width
        )
        return

    # 1. Rotate gradient into SOAP coordinates.
    z = rotation.rotate(gradient, 'forward')

    # 2. Adam in rotated coordinates.
    state['step'] += 1
    fp32.ema_(state['M'], z, coef['beta1'], coef['complement1'])
    fp32.ema_(state['V'], z.square(), coef['beta2'], coef['complement2'])

    variance_after_adam = state['V']
    denominator = state['V'].sqrt()
    sqrt_variance = denominator.detach().clone() if boundaries else None
    denominator.add_(coef['eps'])

    c = state['M'] / denominator
    step_size = fp32.step_size(coef, state['step'], correct_bias)

    # 3. Rotate update back and modify local weights.
    u = rotation.rotate(c, 'reverse')
    param.addcmul_(u, -step_size, value=1)

    predecay_weight = param.detach().clone() if boundaries else None
    if weight_decay > 0:
        param.addcmul_(param, coef['decay'], value=1)

    # 4. Preserve momentum in original coordinates before basis refresh.
    moment_after_adam = state['M']
    native_m = rotation.rotate(state['M'], 'reverse')

    # 5. Update BC Gram statistics; refresh TP bases when scheduled.
    bootstrap.form_grams(gradient, beta=shampoo_beta)

    if refresh_interval and state['step'] % refresh_interval == 0:
        state['V'] = refresh_qr(bootstrap, state['V'])
        rotation.update_bases(*bootstrap.state['Q'])

    # 6. Re-express momentum in the current basis (even without refresh).
    state['M'] = rotation.rotate(native_m, 'forward')

    if boundaries:
        return dict(
            Z=z, M_adam=moment_after_adam, V=state['V'],
            C=c, U=u, M_native=native_m, M=state['M'],
            W=param, step_size=step_size, V_a=variance_after_adam,
            sqrt_V=sqrt_variance, denominator=denominator,
            W_predecay=predecay_weight
        )


def panels(n, width, world):
    for owner in range(world):
        lo, hi = interval(n, owner, world)
        for start in range(lo, hi, width):
            yield start, min(start+width, hi), owner


class TPRotation:
    def __init__(self, ql, qr, shape, axis, width):
        self.m, self.n = shape
        self.axis, self.width = axis, width
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.dtype = torch.float32

        if axis not in (0, 1) or not 0 < width < min(shape):
            raise ValueError('Axis must be 0/1; panels must be narrower than both dimensions')

        # Buffer allocations survive basis refreshes.
        self._broadcast_buffers = {}
        self.update_bases(ql, qr)

    def update_bases(self, ql, qr):
        """Install new TP eigenbases without discarding communication buffers."""
        if ql.dtype != torch.float32 or qr.dtype != torch.float32:
            raise ValueError('TPRotation requires FP32 bases')
        if ql.device != qr.device:
            raise ValueError('Both bases must be on the same GPU')
        if hasattr(self, 'ql') and ql.device != self.ql.device:
            raise ValueError('Basis refresh must keep the same GPU')

        for q, n in ((ql, self.m), (qr, self.n)):
            lo, hi = interval(n, self.rank, self.world)
            expected = (hi-lo, n) if self.axis == 0 else (n, hi-lo)
            if tuple(q.shape) != expected or not q.is_cuda:
                raise ValueError(f'Expected delivered TP basis {expected}')

        self.ql, self.qr = ql, qr

    def rotate(self, x, direction):
        if direction not in ('forward', 'reverse'):
            raise ValueError(direction)
        a, z = interval((self.m, self.n)[self.axis], self.rank, self.world)
        expected = (z-a, self.n) if self.axis == 0 else (self.m, z-a)
        if tuple(x.shape) != expected or x.device != self.ql.device:
            raise ValueError(f'Expected local input {expected} on basis device')
        if x.dtype != torch.float32:
            raise ValueError("TPRotation requires FP32 input")

        # Two distributed GEMMs with one local-shard-sized intermediate.
        m, n, axis = self.m, self.n, self.axis
        # Forward overwrites every middle element; reverse overwrites every out element.
        middle = torch.empty_like(x) if direction == 'forward' else torch.zeros_like(x)
        out = torch.zeros_like(x) if direction == 'forward' else torch.empty_like(x)
        width = self.width

        def broadcast(piece, shape, owner):
            packet = self._broadcast_buffers.get(shape)
            if packet is None:
                packet = torch.empty(shape, dtype=self.dtype, device=x.device)
                self._broadcast_buffers[shape] = packet

            # Prior consumers and the next collective are ordered on this stream.
            if self.rank == owner:
                packet.copy_(piece)

            dist.broadcast(packet, src=owner)
            return packet

        if axis == 0:
            for start, stop, owner in panels(m, width, self.world):
                lo, _ = interval(m, owner, self.world)
                if direction == 'forward':
                    piece = self.ql[:, start:stop].T @ x
                    dist.reduce(piece, dst=owner)
                    if self.rank == owner:
                        middle[start-lo:stop-lo].copy_(piece)
                else:
                    piece = broadcast(x[start-lo:stop-lo] if self.rank == owner else None,
                                      (stop-start, n), owner)
                    middle.addmm_(self.ql[:, start:stop], piece)

            for start, stop, owner in panels(n, width, self.world):
                lo, _ = interval(n, owner, self.world)
                piece = broadcast(self.qr[start-lo:stop-lo] if self.rank == owner else None,
                                  (stop-start, n), owner)
                if direction == 'forward':
                    out.addmm_(middle[:, start:stop], piece)
                else:
                    out[:, start:stop] = middle @ piece.T
        else:
            for start, stop, owner in panels(m, width, self.world):
                lo, _ = interval(m, owner, self.world)
                piece = broadcast(self.ql[:, start-lo:stop-lo] if self.rank == owner else None,
                                  (m, stop-start), owner)
                if direction == 'forward':
                    middle[start:stop] = piece.T @ x
                else:
                    middle.addmm_(piece, x[start:stop])

            for start, stop, owner in panels(n, width, self.world):
                lo, _ = interval(n, owner, self.world)
                if direction == 'forward':
                    piece = broadcast(middle[:, start-lo:stop-lo] if self.rank == owner else None,
                                      (m, stop-start), owner)
                    out.addmm_(piece, self.qr[start:stop])
                else:
                    piece = middle @ self.qr[start:stop].T
                    dist.reduce(piece, dst=owner)
                    if self.rank == owner:
                        out[:, start-lo:stop-lo].copy_(piece)

        # Completion is stream-ordered; callers must respect stream dependencies.
        return out


def tp_indices(b, n):
    lo, hi = interval(n, b.rank, b.world)
    return (list(range(lo, hi)), list(range(n))) if b.axis == 0 else (
        list(range(n)), list(range(lo, hi)))


@torch.no_grad()
def owner_product(b, a, q, n):
    """Multiply a block-cyclic Gram by a TP basis, returning TP shards."""
    rows, cols = tp_indices(b, n)
    ar, ac = indices(n, b.block, b.grid, b.rank)

    if not hasattr(b, '_product_indices'):
        b._product_indices = {}

    key = (n, q.device)
    if key not in b._product_indices:
        b._product_indices[key] = [torch.tensor(x, device=q.device, dtype=torch.long) for x in (rows, ar, ac)]

    rr, ari, aci = b._product_indices[key]

    out = torch.empty_like(q)
    ranges = [(owner, *interval(n, owner, b.world)) for owner in range(b.world)] if b.axis == 1 else [(None, 0, n)]
    width_limit = min(b.block, max(1, n//2))

    for owner, lo, hi in ranges:
        for start in range(lo, hi, width_limit):
            stop = min(hi, start+width_limit)
            width = stop-start
            panel = q.new_zeros((n, width))

            if b.axis == 0:
                panel[rr] = q[:, start:stop]
                dist.all_reduce(panel)
            else:
                if b.rank == owner:
                    panel.copy_(q[:, start-lo:stop-lo])
                dist.broadcast(panel, src=owner)

            partial = torch.zeros_like(panel)
            partial[ari] = a @ panel[aci]

            if b.axis == 1:
                dist.reduce(partial, dst=owner)
                if b.rank == owner:
                    out[:, start-lo:stop-lo] = partial
            else:
                height = (n+b.world-1)//b.world
                if n % b.world == 0:
                    packets = partial
                else:
                    packets = q.new_zeros((b.world, height, width))
                    for rank in range(b.world):
                        rlo, rhi = interval(n, rank, b.world)
                        packets[rank, :rhi-rlo] = partial[rlo:rhi]

                received = q.new_empty((height, width))
                dist.reduce_scatter_tensor(received, packets.view(-1, width))
                out[:, start:stop] = received[:len(rows)]

    return out


def permute_state(b, value, order, side):
    """Stable-key coordinate permutation; native ownership is unchanged."""
    if side != b.axis:
        return value.index_select(side, order)

    n = order.numel()
    lo, hi = interval(n, b.rank, b.world)
    result = torch.empty_like(value)

    for owner in range(b.world):
        a, z = interval(n, owner, b.world)
        for start in range(a, z, b.block):
            stop = min(z, start+b.block)
            wanted = order[start:stop]
            positions = torch.where((wanted >= lo) & (wanted < hi))[0]

            shape = list(value.shape)
            shape[side] = stop-start
            packet = value.new_zeros(shape)
            packet.index_copy_(side, positions, value.index_select(side, wanted[positions]-lo))

            dist.reduce(packet, dst=owner)
            if b.rank == owner:
                result.narrow(side, start-lo, stop-start).copy_(packet)

    return result


@torch.no_grad()
def refresh_qr(b, variance):
    """Refresh bases with QR(GG Q), then permute variance by Rayleigh order.

    Replace the bases only after both QR calls succeed.
    """
    if b.dtype != torch.float32 or variance.dtype != torch.float32:
        raise ValueError('Full QR refresh requires FP32 bases and variance')

    bases, orders, last = [], [], []
    for n, gram, q in zip(b.shape, b.grams, b.state['Q']):
        rows, cols = tp_indices(b, n)
        power = owner_product(b, gram, q, n)

        estimate = q.new_zeros(n)
        estimate[torch.tensor(cols, device=q.device, dtype=torch.long)] = (q*power).sum(0)
        dist.all_reduce(estimate)

        order = torch.argsort(estimate, descending=True, stable=True)
        power = permute_state(b, power, order, 1)

        work = power  # QR may overwrite the now-dead power product.
        new = torch.empty_like(q)

        torch.cuda.synchronize()
        width = 64 if _tuned_blocks(b.shape, b.world, b.grid) else 32
        stats = blocked_qr.householder(work, new, n, rows, cols, width)
        if stats['backend'] != 'blocked_tp':
            raise RuntimeError('Blocked TP QR dispatch mismatch')

        torch.cuda.synchronize()

        bases.append(new)
        orders.append(order)
        last.append(dict(order=None, estimate=None, diagnostic_capture='disabled',
                         residual=None, orthogonality=None, validation='disabled',
                         backend='blocked_tp', sort_policy='stable_exact_keys_v1', qr_dispatch=stats))

    for side, order in enumerate(orders):
        variance = permute_state(b, variance, order, side)

    b.state['Q'] = bases
    b.last_refresh = last

    return variance


class DistributedSOAP(torch.optim.Optimizer):
    """FP32 SOAP for row- and column-sharded TP matrices.

    `self.state[p]` owns Adam moments/step; `self._bootstraps[p]` owns
    Gram statistics, eigenbases, and the reusable rotation executor.
    layouts[param] = (global_shape, axis), with axis 0 or 1.
    Torch WORLD and MPI ranks must match, including parameter order.
    Checkpoints are rank-local; save model weights separately.
    """

    def __init__(
        self, params, *, layouts, elpa_library=None, mpi_comm=None,
        tp_group=None, lr=.003, betas=(.95, .95), eps=1e-8,
        weight_decay=.01, shampoo_beta=.95, correct_bias=True,
        refresh_interval=10, rotation_width=512, block_size=None,
        process_grid=None, precision='fp32',
        rank_reduction=False, coupled_gram=False,
        fuse_sketch_probes=False, wide_completion=False,
        pipeline_recovery=False, overlap_gram_eigensolve=False,
        optimize_validation=False, completion_width=512, recovery_width=512
    ):
        # Require matching Torch and MPI ranks.
        if not dist.is_initialized():
            raise ValueError("Initialize Torch distributed first")

        if tp_group is not None and tp_group is not dist.group.WORLD:
            raise ValueError("Only Torch WORLD is supported")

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
            recovery_width=recovery_width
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
                          rank_ceiling=ceiling, **kwargs)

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

        for p, index in zip(parameters, ids):
            saved = packed['state'].get(index)
            if not saved:
                continue

            if not isinstance(saved['step'], int) or saved['step'] < 0:
                raise ValueError('Invalid checkpoint step')
            if any(saved[k].dtype != torch.float32 or saved[k].shape != p.shape for k in ('M','V')):
                raise ValueError('Checkpoint moments must match FP32 local ownership')

            if self.layouts[p][1] is not None:
                shape, axis = self.layouts[p]
                for n, q in zip(shape, saved['Q']):
                    lo, hi = interval(n, self.rank, self.world)
                    expected = (hi-lo,n) if axis == 0 else (n,hi-lo)
                    if q.dtype != torch.float32 or tuple(q.shape) != expected:
                        raise ValueError('Checkpoint bases must match FP32 local ownership')
                if len(saved['Q']) != 2 or len(saved['GG']) != 2:
                    raise ValueError('Checkpoint requires both full-factor local states')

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

                for target, value in zip(b.grams, state.pop('GG')):
                    if value.dtype != torch.float32 or value.shape != target.shape:
                        raise ValueError('Checkpoint Grams must match FP32 BC ownership')
                    target.copy_(value)

                b.state['Q'] = state.pop('Q')
                b.rotation = TPRotation(
                    *b.state['Q'], b.shape, b.axis, group['rotation_width']
                )

    def close(self):
        for b in self._bootstraps.values():
            b.close()
        for group in self._groups:
            dist.destroy_process_group(group)
