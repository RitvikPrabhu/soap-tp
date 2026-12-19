"""Group only transport and elementwise work on homogeneous SOAP updates.

No matrix contraction, accumulation order, or reduction size changes. Each
rank holds at most a bounded group of local shards and one panel per layer.
"""
import torch
import torch.distributed as dist

from . import distributed as op


def _eligible(opt, group):
    ps = group['params']
    if (len(ps) < 2 or len(set(ps)) != len(ps) or not group['refresh_interval']
            or not group['skip_redundant_momentum_rotation']):
        return False
    # Mutable scalar tensors need the original per-parameter validation.
    if any(type(x) not in (float, int) for x in (
            group['lr'], *group['betas'], group['eps'], group['weight_decay'],
            group['shampoo_beta'])):
        return False
    first = None
    for p in ps:
        b = opt._bootstraps.get(p)
        state = opt.state.get(p)
        if (not state or b is None or b.rotation is None
                or not b.rotation.shared_gradient or not b.rotation.shared_basis
                or b.rotation.batch or not b.native_gram
                or b.moment_layout != b.axis or b.basis_layouts != (1, 1)
                or p.grad is None or p.grad.dtype != torch.float32):
            return False
        t = state['step']
        if (t+1) % group['refresh_interval'] == 0:
            return False
        key = (b.shape, b.axis, b.block, b.grid, b.rotation.width, t,
               tuple(b.streams), tuple(b.groups), p.device,
               state['M'].stride(), state['V'].stride())
        if first is None:
            first = key
        elif first != key:
            return False
    return True


def _panel(xs, buffers, start, end, rank, world, size, group):
    # Some 256-row panels straddle TP owners, e.g. 3072/8 = 384.
    width, d = end-start, xs[0].shape[1]
    count = len(xs)
    if width not in buffers:
        buffers[width] = xs[0].new_empty(count, width, d)
    out = buffers[width]
    for owner in range(world):
        lo, hi = op.interval(size, owner, world)
        left, right = max(start, lo), min(end, hi)
        if left >= right:
            continue
        n = right-left
        packet = out if n == width else out.new_empty(count, n, d)
        if rank == owner:
            torch.stack([x[left-lo:right-lo] for x in xs], out=packet)
        dist.broadcast(packet, src=owner, group=group)
        if packet is not out:
            out[:, left-start:right-start].copy_(packet)
    return out.unbind()


def _prepare(bs, grads, beta):
    b = bs[0]
    side, other = b.axis, 1-b.axis
    n, block = b.shape[side], b.block
    stream = b.streams[side]
    xs = [u.rotation._logical(g) for u, g in zip(bs, grads)]
    # The other Gram retains exactly the old reduce calls and tile arithmetic.
    jobs = [u.gram_tiles(g, other, beta) for u, g in zip(bs, grads)]
    with torch.cuda.stream(stream):
        hs = [torch.zeros_like(x) for x in xs]
        complement = 1-beta
    buffers = {}
    for j in range(0, n, block):
        stop = min(j+block, n)
        with torch.cuda.stream(stream):
            panels = _panel(xs, buffers, j, stop, b.rank, b.world, n, b.groups[side])
            for u, x, h, g in zip(bs, xs, hs, panels):
                h.addmm_(u.rotation.A[j:stop].T, g)
                op.ema_(u.grams[side][:, j:stop], x @ g.T, beta, complement)
        if jobs:
            jobs = [job for job in jobs if next(job, False) is not False]
    for job in jobs:
        for _ in job:
            pass
    return hs


def _guard(bs):
    good = torch.stack([torch.isfinite(g).all() for b in bs for g in b.grams])
    ok = good.all().to(torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise ValueError("Nonfinite Gram values. Reload state before retrying.")


def _apply(p, state, u, coef, eta, decay):
    p.addcmul_(u, -eta, value=1)
    if decay > 0:
        p.addcmul_(p, coef['decay'], value=1)
    state['step'] += 1


def _stack_shards(xs):
    # Refresh can change M's stride without changing V or the TP axis.
    # Match each logical input separately so that Adam's output presents
    # the same matrix layout to the reverse GEMM as the unbatched path.
    if xs[0].stride(0) == 1 and xs[0].stride(1) != 1:
        return torch.stack([x.T for x in xs]).transpose(1, 2)
    return torch.stack(xs)


def _update(ps, states, bs, hs, coef, eta, decay):
    r = bs[0].rotation
    ms = [r._logical(s['M']) for s in states]
    vs = [r._logical(s['V']) for s in states]
    m, v = _stack_shards(ms), _stack_shards(vs)
    ks = [torch.zeros_like(h) for h in hs]
    packets = {}
    for start, stop, owner in op.panels(r.d, r.width, r.world):
        w = stop-start
        if w not in packets:
            packets[w] = m.new_empty(len(ps), r.d, w)
        packet = packets[w]
        if r.rank == owner:
            lo, _ = op.interval(r.d, owner, r.world)
            torch.stack([b.rotation.B[:, start-lo:stop-lo] for b in bs], out=packet)
        dist.broadcast(packet, src=owner)
        pieces = packet.unbind()
        # A packed basis slice can lose the original 16-byte alignment and
        # change FP32 rounding in the reverse product. Copy only those slices.
        panel_bytes = packet.stride(0) * packet.element_size()
        if panel_bytes % 16:
            pieces = tuple(q.clone() if i * panel_bytes % 16 else q
                           for i, q in enumerate(pieces))
        z = torch.stack([h @ q for h, q in zip(hs, pieces)])
        c = op.adam_update(m[:, :, start:stop], v[:, :, start:stop], z, coef)[0]
        for k, direction, q in zip(ks, c.unbind(), pieces):
            k.addmm_(direction, q.T)
    for dest, src in zip(ms+vs, m.unbind()+v.unbind()):
        dest.copy_(src)
    for p, state, b, k in zip(ps, states, bs, ks):
        # Retain each matrix's reduction shape and owner order.
        u = r._logical(b.rotation._left(k, False))
        _apply(p, state, u, coef, eta, decay)


def run(opt, group, layers):
    if not _eligible(opt, group):
        return False
    ps = group['params']
    bs = [opt._bootstraps[p] for p in ps]
    p, b = ps[0], bs[0]
    coef = op.coefficients(b.scalar_cache, p, group['lr'], group['betas'],
                           group['eps'], group['weight_decay'])
    eta = op.step_size(coef, opt.state[p]['step']+1, group['correct_bias'])
    beta = group['shampoo_beta']
    if getattr(b, '_gram_beta_configuration', None) != (beta, p.device):
        b._gram_beta = op.scalar(beta, p, beta=True)
        b._gram_beta_configuration = (beta, p.device)
    caller = torch.cuda.current_stream(p.device)
    if p.is_cuda:
        for stream in b.streams:
            stream.wait_stream(caller)
    chunks = []
    for i in range(0, len(ps), layers):
        part, boots = ps[i:i+layers], bs[i:i+layers]
        hs = _prepare(boots, [q.grad for q in part], b._gram_beta)
        chunks.append((part, boots, hs))
    if p.is_cuda:
        for stream in b.streams:
            caller.wait_stream(stream)
        for _, _, hs in chunks:
            for h in hs:
                h.record_stream(caller)
    _guard(bs)
    for part, boots, hs in chunks:
        _update(part, [opt.state[q] for q in part], boots, hs, coef, eta, group['weight_decay'])
    return True
