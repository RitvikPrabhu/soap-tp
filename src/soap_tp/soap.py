"""Full-factor SOAP: native TP parameters/moments/bases, block-cyclic Grams.

soap_step is the algorithm; DistributedSOAP adds parameter groups, common
unscaling/clipping and rank-local checkpoints. FP32 master weights/bases only;
FP16/BF16 gradients are converted before computation, not lower-precision SOAP.
Torch WORLD must match the MPI communicator. No tensor is globally gathered.
"""
import math
import time

import torch
import torch.distributed as dist

from .bootstrap import TPBootstrap, indices, interval
from . import blocked_qr


@torch.no_grad()
def soap_step(param, gradient, state, *, bootstrap, rotation_width=512,
              lr=.003, betas=(.95, .95), eps=1e-8, weight_decay=.01,
              shampoo_beta=.95, correct_bias=True, refresh_interval=10,
              boundaries=False):
    """Mutate an FP32 local parameter shard and its persistent local state.

    Call with state={} initially and an owned TPBootstrap context. Gradients
    must already be unscaled/clipped and complete native TP shards. The first
    gradient builds bases but performs NO parameter/moment/counter update.
    Every return completes the same streams/fences as the qualified baseline.
    ``boundaries`` exposes existing local intermediates for numerical replay.
    A zero refresh_interval is for fixed-basis experiments, not normal SOAP.
    """
    if param.dtype != torch.float32 or bootstrap.dtype != torch.float32:
        raise ValueError('Full SOAP requires FP32 master weights and bases')
    if gradient.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError('Supported gradients are FP16, BF16 or FP32')
    if refresh_interval < 0:
        raise ValueError('Refresh interval must be nonnegative')
    if not state:
        state.update(step=0, M=torch.zeros_like(param), V=torch.zeros_like(param),
                     rotation=None, done=torch.cuda.Event(), times={})
    g = gradient.to(param.dtype)
    if state['rotation'] is None:
        # L <- beta_s L + (1-beta_s) G G.T, R similarly with G.T G.
        # Grams stay BC. Only validated/canonicalized initial bases become TP.
        if bootstrap.state['ready']:
            bootstrap.form_grams(g, beta=shampoo_beta)
        else:
            bootstrap.run(g, beta=shampoo_beta)
        bases = [q.to(param.dtype) for q in bootstrap.state['Q']]
        state['rotation'] = TPRotation(*bases, bootstrap.shape, bootstrap.axis, rotation_width)
        state['done'].record()
        state['done'].synchronize()
        return None

    times = state['times'] = {}
    start = time.perf_counter()
    # Z = Q_L.T G Q_R, using delivered TP bases and bounded owner panels.
    z = rotate(state['rotation'], g, 'forward', param.dtype)
    times['forward'] = time.perf_counter()-start
    start = time.perf_counter()
    beta1, beta2 = betas
    state['step'] += 1
    step = state['step']
    state['M'].mul_(beta1).add_(z, alpha=1-beta1)
    state['V'].mul_(beta2).add_(z.square(), alpha=1-beta2)
    c = state['M'] / state['V'].sqrt().add_(eps)
    step_size = lr
    if correct_bias:
        step_size *= (1-beta2**step)**.5/(1-beta1**step)
    torch.cuda.current_stream().synchronize()
    times['local_adam'] = time.perf_counter()-start
    start = time.perf_counter()
    # W <- W - eta Q_L C Q_R.T, THEN reference post-update weight decay.
    u = rotate(state['rotation'], c, 'reverse', param.dtype)
    param.add_(u, alpha=-step_size)
    if weight_decay > 0:
        param.add_(param, alpha=-lr*weight_decay)
    torch.cuda.current_stream().synchronize()
    times['reverse_and_weights'] = time.perf_counter()-start

    # Preserve finite-precision recurrence: even ordinary steps round-trip M.
    # First leave OLD coordinates, update Grams, optionally refresh, then enter
    # NEW coordinates. V is permuted by the stable Rayleigh-key order, not rotated.
    start = time.perf_counter()
    moment_after_adam = state['M']
    native_m = rotate(state['rotation'], state['M'], 'reverse', param.dtype)
    times['moment_reverse'] = time.perf_counter()-start
    start = time.perf_counter()
    bootstrap.form_grams(g, beta=shampoo_beta)
    times['gram_ema'] = time.perf_counter()-start
    start = time.perf_counter()
    if refresh_interval and step % refresh_interval == 0:
        state['V'] = refresh_qr(bootstrap, state['V'])
        state['rotation'] = TPRotation(*bootstrap.state['Q'], bootstrap.shape, bootstrap.axis, rotation_width)
        times['refresh'] = time.perf_counter()-start
        start = time.perf_counter()
    state['M'] = rotate(state['rotation'], native_m, 'forward', param.dtype)
    state['done'].record()
    state['done'].synchronize()
    times['moment_forward'] = time.perf_counter()-start
    if boundaries:
        return dict(Z=z, M_adam=moment_after_adam, V=state['V'], C=c, U=u,
                    M_native=native_m, M=state['M'], W=param, step_size=step_size)


def rotate(rotation, value, direction, dtype):
    """Basis rotation plus the retained complete-return conversion fence."""
    result = rotation.rotate(value.to(dtype), direction, mode='baseline')
    result = result.to(dtype)
    torch.cuda.current_stream().synchronize()
    return result


def bounds(n, rank, world):
    return n*rank//world, n*(rank+1)//world


def panels(n, width, world, split_owners):
    for owner in range(world) if split_owners else (None,):
        lo, hi = bounds(n, owner, world) if owner is not None else (0, n)
        for start in range(lo, hi, width):
            yield start, min(start+width, hi), owner


class TPRotation:
    def __init__(self, ql, qr, shape, axis, width):
        self.m, self.n = shape
        self.axis, self.width = axis, width
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.ql, self.qr = ql, qr
        self.dtype = ql.dtype
        if axis not in (0, 1) or not 0 < width < min(shape):
            raise ValueError('Axis must be 0/1; panels must be narrower than both dimensions')
        if self.dtype not in (torch.float32, torch.float64) or qr.dtype != self.dtype:
            raise ValueError('Bases must use FP32 or FP64 accumulation precision')
        for q, n in ((ql, self.m), (qr, self.n)):
            a, z = bounds(n, self.rank, self.world)
            expected = (z-a, n) if axis == 0 else (n, z-a)
            if tuple(q.shape) != expected or not q.is_cuda:
                raise ValueError(f'Expected delivered TP basis {expected}')
        self.scratch_bytes = 0

    def rotate(self, x, direction, mode='baseline'):
        if direction not in ('forward', 'reverse') or mode != 'baseline':
            raise ValueError((direction, mode))
        a, z = bounds((self.m, self.n)[self.axis], self.rank, self.world)
        expected = (z-a, self.n) if self.axis == 0 else (self.m, z-a)
        if tuple(x.shape) != expected or x.device != self.ql.device:
            raise ValueError(f'Expected local input {expected} on basis device')
        if x.dtype not in (torch.float16, torch.bfloat16, self.dtype):
            raise ValueError('Input precision must match bases or be FP16/BF16')
        x = x.to(self.dtype)
        return self._baseline(x, direction)

    def _baseline(self, x, direction):
        """Two distributed GEMMs, each completed before the next; local full mid."""
        m, n, axis = self.m, self.n, self.axis
        begin = torch.cuda.Event(enable_timing=True)
        begin.record()
        completed = []
        middle, out = torch.zeros_like(x), torch.zeros_like(x)
        width = self.width
        calls = 0
        shapes = []
        payload = 0

        def broadcast(piece, shape, owner):
            packet = torch.empty(shape, dtype=self.dtype, device=x.device)
            if self.rank == owner:
                packet.copy_(piece)
            dist.broadcast(packet, src=owner)
            return packet

        if axis == 0:
            for start, stop, owner in panels(m, width, self.world, True):
                lo, _ = bounds(m, owner, self.world)
                b = stop-start
                payload += b*n
                shapes.append((b,n,x.shape[0]) if direction=='forward' else (x.shape[0],n,b))
                if direction == 'forward':
                    piece = self.ql[:, start:stop].T @ x
                    dist.reduce(piece, dst=owner)
                    if self.rank == owner:
                        middle[start-lo:stop-lo].copy_(piece)
                else:
                    piece = broadcast(x[start-lo:stop-lo] if self.rank == owner else None,
                                      (stop-start, n), owner)
                    middle.addmm_(self.ql[:, start:stop], piece)
                calls += 1
            for start, stop, owner in panels(n, width, self.world, True):
                lo, _ = bounds(n, owner, self.world)
                b = stop-start
                payload += b*n
                shapes.append((x.shape[0],n,b) if direction=='forward' else (x.shape[0],b,n))
                piece = broadcast(self.qr[start-lo:stop-lo] if self.rank == owner else None,
                                  (stop-start, n), owner)
                if direction == 'forward':
                    out.addmm_(middle[:, start:stop], piece)
                else:
                    out[:, start:stop] = middle @ piece.T
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    completed.append(event)
                calls += 1
        else:
            for start, stop, owner in panels(m, width, self.world, True):
                lo, _ = bounds(m, owner, self.world)
                b = stop-start
                payload += m*b
                shapes.append((b,x.shape[1],m) if direction=='forward' else (m,x.shape[1],b))
                piece = broadcast(self.ql[:, start-lo:stop-lo] if self.rank == owner else None,
                                  (m, stop-start), owner)
                if direction == 'forward':
                    middle[start:stop] = piece.T @ x
                else:
                    middle.addmm_(piece, x[start:stop])
                calls += 1
            for start, stop, owner in panels(n, width, self.world, True):
                lo, _ = bounds(n, owner, self.world)
                b = stop-start
                payload += m*b
                shapes.append((m,x.shape[1],b) if direction=='forward' else (m,b,x.shape[1]))
                if direction == 'forward':
                    piece = broadcast(middle[:, start-lo:stop-lo] if self.rank == owner else None,
                                      (m, stop-start), owner)
                    out.addmm_(piece, self.qr[start:stop])
                else:
                    piece = middle @ self.qr[start:stop].T
                    dist.reduce(piece, dst=owner)
                    if self.rank == owner:
                        out[:, start-lo:stop-lo].copy_(piece)
                calls += 1
        if not completed:
            # The specified final panel orientation needs all contributions/ranks.
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            completed.append(event)
        torch.cuda.current_stream().synchronize()
        self.metrics = dict(mode='baseline', gemm_calls=calls,
                            gemm_shapes=shapes,collective_calls=calls,
                            collective_argument_bytes=payload*x.element_size(),
                            panel_complete_s=[begin.elapsed_time(e)/1000 for e in completed],
                            local_intermediate_bytes=middle.numel()*middle.element_size(),
                            output_bytes=out.numel()*out.element_size(),
                            scratch_bytes=middle.numel()*middle.element_size()+2*max(m,n)*width*x.element_size(),
                            retained_panel_scratch_bytes=self.scratch_bytes,
                            physical_traffic='NOT_MEASURED')
        return out


def tp_indices(b, n):
    lo, hi = interval(n, b.rank, b.world)
    return (list(range(lo, hi)), list(range(n))) if b.axis == 0 else (
        list(range(n)), list(range(lo, hi)))


@torch.no_grad()
def owner_product(b, a, q, n, *, bc_left=False, transpose=False):
    """A Q (or A.T Q): BC/TP input, TP output, bounded replicated panels."""
    rows, cols = tp_indices(b, n)
    ar, ac = indices(n, b.block, b.grid, b.rank) if bc_left else (rows, cols)
    rr, ari, aci = [torch.tensor(x, device=q.device, dtype=torch.long) for x in (rows, ar, ac)]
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
            if transpose:
                partial[aci] = a.T @ panel[ari]
            else:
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
    """Power iteration QR(GG Q), stable exact Rayleigh ordering, guarded publish.

    Full bases stay native TP. Three products per basis (power, reconstruction,
    orthogonality) and all suffix/native QR collectives are retained. A failed
    second basis cannot publish the first or permute the caller's variance.
    """
    if b.dtype != torch.float32 or variance.dtype != torch.float32:
        raise ValueError('Full QR refresh requires FP32 bases and variance')
    bases, orders, last = [], [], []
    for n, gram, q in zip(b.shape, b.grams, b.state['Q']):
        rows, cols = tp_indices(b, n)
        power = owner_product(b, gram, q, n, bc_left=True)
        estimate = q.new_zeros(n)
        estimate[torch.tensor(cols, device=q.device)] = (q*power).sum(0)
        dist.all_reduce(estimate)
        order = torch.argsort(estimate, descending=True, stable=True)
        power = permute_state(b, power, order, 1)
        work = power.clone()
        new = torch.empty_like(q)
        torch.cuda.synchronize()
        stats = blocked_qr.householder(work, new, n, rows, cols, 32)
        if stats['backend'] != 'blocked_tp':
            raise RuntimeError('Blocked TP QR dispatch mismatch')
        torch.cuda.synchronize()
        rr = torch.tensor(rows, device=q.device)[:, None]
        cc = torch.tensor(cols, device=q.device)[None, :]
        r = work.masked_fill(rr > cc, 0)
        residual = owner_product(b, new, r, n)-power
        orth = owner_product(b, new, new, n, transpose=True)-(rr == cc).to(q.dtype)
        norms = torch.stack([residual.square().sum(), power.square().sum(), orth.square().sum()])
        dist.all_reduce(norms)
        residual_norm, power_norm, orth_norm = norms.sqrt().tolist()
        if not (math.isfinite(residual_norm) and math.isfinite(orth_norm)
                and residual_norm <= 2e-6+2e-4*power_norm
                and orth_norm <= 2e-6+2e-4*math.sqrt(n)):
            raise RuntimeError(('Invalid refresh QR', n, residual_norm, power_norm, orth_norm))
        bases.append(new)
        orders.append(order)
        last.append(dict(order=order.detach().cpu(), estimate=estimate.detach().cpu(),
                         residual=residual_norm, orthogonality=orth_norm,
                         backend='blocked_tp', sort_policy='stable_exact_keys_v1', qr_dispatch=stats))
    for side, order in enumerate(orders):
        variance = permute_state(b, variance, order, side)
    b.state['Q'] = bases
    b.last_refresh = last
    return variance


class DistributedSOAP(torch.optim.Optimizer):
    """Thin PyTorch interface to soap_step, with explicit local TP layouts.

    ``layouts[param] = (global_shape, axis)``: axis 0/1 for TP matrices; None
    only for replicated vectors with complete gradients averaged across ranks.
    All ranks must use identical parameter/group order. Only Torch WORLD with
    the matching MPI communicator is supported, not arbitrary TP subgroups.
    Checkpoint model weights separately; optimizer checkpoints are rank-local
    tensors/metadata and require the same ownership and parameter order.
    """
    def __init__(self, params, *, layouts, elpa_library=None, mpi_comm=None,
                 tp_group=None, lr=.003, betas=(.95, .95), eps=1e-8,
                 weight_decay=.01, shampoo_beta=.95, correct_bias=True,
                 refresh_interval=10, rotation_width=512, block_size=None,
                 process_grid=None):
        if not dist.is_initialized():
            raise ValueError('Initialize matching Torch and MPI communicators first')
        if tp_group is not None and tp_group is not dist.group.WORLD:
            raise ValueError('Only the matching Torch WORLD TP group is supported')
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.layouts = {p: (tuple(shape), axis) for p, (shape, axis) in layouts.items()}
        self.library, self.comm = elpa_library, mpi_comm
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        shampoo_beta=shampoo_beta, correct_bias=correct_bias,
                        refresh_interval=refresh_interval, rotation_width=rotation_width,
                        block_size=block_size, process_grid=process_grid)
        super().__init__(params, defaults)
        parameters = [p for group in self.param_groups for p in group['params']]
        if not parameters or set(parameters) != set(self.layouts):
            raise ValueError('Every parameter requires exactly one explicit TP layout')
        if len({p.device for p in parameters}) != 1:
            raise ValueError('Parameters must share one device')
        self._bootstraps = {}
        self._groups = []
        self.last_step = {}
        matrices = False
        for group in self.param_groups:
            if (group['lr'] < 0 or group['eps'] < 0 or group['weight_decay'] < 0
                    or any(not 0 <= b < 1 for b in group['betas'])
                    or not 0 <= group['shampoo_beta'] < 1 or group['refresh_interval'] < 1):
                raise ValueError('Invalid SOAP hyperparameters')
            for p in group['params']:
                shape, axis = self.layouts[p]
                if p.dtype != torch.float32:
                    raise ValueError('SOAP requires FP32 master parameters')
                if axis is None:
                    if len(shape) != 1 or tuple(p.shape) != shape:
                        raise ValueError('Only replicated vectors may omit a TP axis')
                    continue
                if len(shape) != 2 or axis not in (0, 1):
                    raise ValueError('Matrix layout requires a global shape and TP axis 0/1')
                lo, hi = interval(shape[axis], self.rank, self.world)
                expected = list(shape); expected[axis] = hi-lo
                if not p.is_cuda or list(p.shape) != expected:
                    raise ValueError(('Expected FP32 native TP GPU matrix', expected))
                if not 0 < group['rotation_width'] < min(shape):
                    raise ValueError('Rotation panels must be narrower than both dimensions')
                matrices = True
        if matrices:
            if (mpi_comm is None or (mpi_comm.rank, mpi_comm.size) != (self.rank, self.world)
                    or self.world not in (2, 4, 8)):
                raise ValueError('Native matrix SOAP requires matching MPI WORLD with 2/4/8 ranks')
            if blocked_qr.panel_library is None:
                raise RuntimeError('SOAP_BLOCKED_PANEL_LIBRARY must select the qualified native kernel')
            self._streams = [torch.cuda.Stream(), torch.cuda.Stream()]
            self._groups = [dist.new_group(list(range(self.world))) for _ in range(2)]

    def _bootstrap(self, p, group):
        shape, axis = self.layouts[p]
        block = group['block_size'] or (32 if min(shape) >= 128 else 8)
        b = TPBootstrap(shape, axis, self.library, self.comm, block,
                        group['process_grid'], torch.float32, solver=1, groups=self._groups)
        b.streams = self._streams
        self._bootstraps[p] = b
        return b

    @torch.no_grad()
    def step(self, closure=None, *, grad_scale=1., clip_norm=1.):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not math.isfinite(grad_scale) or not math.isfinite(clip_norm) or grad_scale <= 0 or clip_norm <= 0:
            raise ValueError('Scale and clipping norm must be positive')
        parameters = [p for group in self.param_groups for p in group['params']]
        device = parameters[0].device
        # Same coordinated participation check and global clipping as the
        # qualified training adapter; replicated vectors contribute only once.
        present = torch.tensor([p.grad is not None for p in parameters], device=device, dtype=torch.int32)
        low, high = present.clone(), present.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        if not torch.equal(low, high):
            raise ValueError('Missing-gradient participation differs between TP ranks')
        gradients = {p: p.grad.float()/grad_scale for p in parameters if p.grad is not None}
        squared = torch.zeros((), device=device, dtype=torch.float32)
        for p, g in gradients.items():
            replicated = self.layouts[p][1] is None
            if replicated:
                dist.all_reduce(g)
                g.div_(self.world)
            squared += g.square().sum()/(self.world if replicated else 1)
        dist.all_reduce(squared)
        if not torch.isfinite(squared):
            self.last_step = dict(skipped=True, reason='nonfinite gradient norm')
            return loss
        norm = squared.sqrt()
        coefficient = (clip_norm/(norm+1e-6)).clamp(max=1)
        for group in self.param_groups:
            for p in group['params']:
                if p not in gradients:
                    continue
                g = gradients[p]*coefficient
                state = self.state[p]
                if self.layouts[p][1] is None:
                    # SOAP precondition_1d=False: ordinary Adam coordinates,
                    # including the first-gradient skip and post-update decay.
                    if not state:
                        state.update(step=0, M=torch.zeros_like(p), V=torch.zeros_like(p))
                        continue
                    state['step'] += 1
                    beta1, beta2 = group['betas']
                    state['M'].mul_(beta1).add_(g, alpha=1-beta1)
                    state['V'].mul_(beta2).add_(g.square(), alpha=1-beta2)
                    step_size = group['lr']
                    if group['correct_bias']:
                        step_size *= (1-beta2**state['step'])**.5/(1-beta1**state['step'])
                    p.add_(state['M']/state['V'].sqrt().add_(group['eps']), alpha=-step_size)
                    if group['weight_decay'] > 0:
                        p.add_(p, alpha=-group['lr']*group['weight_decay'])
                else:
                    b = self._bootstraps.get(p)
                    if b is None:
                        b = self._bootstrap(p, group)
                    soap_step(p, g, state, bootstrap=b, **{k: group[k] for k in
                              ('lr','betas','eps','weight_decay','shampoo_beta','correct_bias',
                               'refresh_interval','rotation_width')})
        self.last_step = dict(skipped=False, gradient_norm=norm.item(),
                             matrices=sum(self.layouts[p][1] is not None for p in gradients),
                             vectors=sum(self.layouts[p][1] is None for p in gradients))
        return loss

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
            local = dict(step=state['step'], M=state['M'].detach().cpu().clone(),
                         V=state['V'].detach().cpu().clone())
            if p in self._bootstraps:
                b = self._bootstraps[p]
                local.update(block=b.block, grid=b.grid,
                             Q=[q.detach().cpu().clone() for q in b.state['Q']],
                             GG=[g.detach().cpu().clone() for g in b.grams])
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
                b = self._bootstrap(p, group)
                if state.pop('block') != b.block or tuple(state.pop('grid')) != b.grid:
                    raise ValueError('Checkpoint Gram block/grid mismatch')
                for target, value in zip(b.grams, state.pop('GG')):
                    if value.dtype != torch.float32 or value.shape != target.shape:
                        raise ValueError('Checkpoint Grams must match FP32 BC ownership')
                    target.copy_(value)
                b.state.update(Q=state.pop('Q'), ready=True)
                state.update(rotation=TPRotation(*b.state['Q'], b.shape, b.axis, group['rotation_width']),
                             done=torch.cuda.Event(), times={})

    def close(self):
        for b in self._bootstraps.values():
            b.close()
        for group in self._groups:
            dist.destroy_process_group(group)
