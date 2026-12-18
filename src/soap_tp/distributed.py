"""Shared FP32 arithmetic, matrix ownership and distributed rotations.

Layout IDs: 0 = rows, 1 = columns, 2 = contiguous grid tiles,
3 = block-cyclic tiles. No optimizer state or eigensolvers live here.
"""
from functools import lru_cache

import torch
import torch.distributed as dist


# --- FP32 arithmetic and guards ---------------------------------------

def scalar(value, reference, *, beta=False, positive=False):
    result = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if result.ndim or not bool(torch.isfinite(result)) or not bool(result >= 0):
        raise ValueError('Require a finite nonnegative scalar after dtype conversion')
    if (beta and not bool(result < 1)) or (positive and not bool(result > 0)):
        raise ValueError('Scalar outside supported domain after dtype conversion')
    return result


def integer_power(base, exponent):
    """Multiply-only squaring; exponent is never converted to a real dtype."""
    if not isinstance(exponent, int) or exponent < 0:
        raise ValueError('Require a nonnegative integer exponent')
    result = torch.ones_like(base)
    while exponent:
        if exponent & 1:
            result = result*base
        exponent >>= 1
        if exponent:
            base = base*base
    return result


def coefficients(state, reference, lr, betas, eps, decay):
    configuration = (lr, *betas, eps, decay)
    if state.get('_scalar_configuration') != configuration:
        rate, beta1, beta2, epsilon, weight_decay = (
            scalar(v, reference, beta=i in (1, 2))
            for i, v in enumerate(configuration))
        one = torch.ones_like(rate)
        decay_coefficient = -(rate*weight_decay)
        if not bool(torch.isfinite(decay_coefficient)):
            raise ValueError('Nonfinite decay coefficient in selected dtype')
        state['_scalar_configuration'] = configuration
        state['_scalars'] = dict(lr=rate, beta1=beta1, beta2=beta2,
            complement1=one-beta1, complement2=one-beta2, eps=epsilon,
            decay=decay_coefficient)
    return state['_scalars']


def step_size(c, step, correct_bias):
    if not correct_bias:
        return c['lr']
    # Compute the bias-correction ratio before multiplying by the learning rate.
    return c['lr']*((1-integer_power(c['beta2'], step)).sqrt()
                    /(1-integer_power(c['beta1'], step)))


def ema_(target, operand, beta, complement):
    # Keep the preceding multiply and the weighted addition separate.
    return target.mul_(beta).addcmul_(operand, complement, value=1)


def bits(value):
    if value.dtype != torch.float32 or value.numel() != 1:
        raise ValueError('Require a single FP32 guard operand')
    return int(value.detach().view(torch.int32).item()) & 0xffffffff


def nonnegative_ratio(bits):
    sign, exponent, fraction = bits >> 31, (bits >> 23) & 255, bits & ((1 << 23)-1)
    if exponent == 255 or (sign and (exponent or fraction)):
        return None
    significand = fraction if exponent == 0 else (1 << 23)+fraction
    power = -149 if exponent == 0 else exponent-150
    return (significand << power, 1) if power >= 0 else (significand, 1 << -power)


def relative_residual(bits):
    value = nonnegative_ratio(bits)
    return value is not None and value[0]*5000 <= value[1]


def orthogonality(bits, dimension):
    value = nonnegative_ratio(bits)
    if value is None or dimension < 1:
        return False
    numerator, denominator = value
    difference = numerator*500000-denominator
    return difference <= 0 or difference*difference <= dimension*(100*denominator)**2


def qr_residual(residual_bits, power_norm_bits):
    residual, power = nonnegative_ratio(residual_bits), nonnegative_ratio(power_norm_bits)
    if residual is None or power is None:
        return False
    xn, xd = residual
    yn, yd = power
    return xn*500000*yd <= xd*(yd+100*yn)


def adam_update(moment, variance, gradient, coef, boundaries=False):
    """The same Adam recurrence for full local shards and completed panels."""
    ema_(moment, gradient, coef['beta1'], coef['complement1'])
    ema_(variance, gradient.square(), coef['beta2'], coef['complement2'])
    denominator = variance.sqrt()
    sqrt_variance = denominator.detach().clone() if boundaries else None
    denominator.add_(coef['eps'])
    return moment / denominator, denominator, sqrt_variance


# --- Ownership and redistribution -------------------------------------

@lru_cache(maxsize=None)
def block_cyclic_indices(n, block, process, count):
    """Ascending global indices owned by one row/column of the process grid."""
    if n < 0 or block < 1 or count < 1 or not 0 <= process < count:
        raise ValueError('Require nonnegative size, positive block/count and a valid process')
    return tuple(i for start in range(process*block, n, count*block)
                 for i in range(start, min(start+block, n)))


def interval(n, rank, world):
    return n * rank // world, n * (rank + 1) // world


def indices(n, block, grid, rank):
    return (block_cyclic_indices(n, block, rank // grid[1], grid[0]),
            block_cyclic_indices(n, block, rank % grid[1], grid[1]))


FLAGS = (
    'skip_redundant_momentum_rotation', 'shared_gradient_panels',
    'shared_basis_panels', 'defer_gram_redistribution',
    'batch_collectives', 'shape_aware_rotation',
)


def options(group):
    return {key: group.get(key, False) for key in FLAGS}


def layout_spec(shape, axis, grid, flags):
    """Return basis layouts and moment layout; shape-only, same on all ranks.

    2D is an experimental heuristic for near-square matrices. Shared panels
    and batched WORLD collectives are 1D algorithms, not forced into 2D.
    """
    grid = tuple(grid)
    if (flags.get('shape_aware_rotation', False) and min(grid) > 1
            and min(shape) >= 2 * max(grid) and max(shape) <= 2 * min(shape)):
        return (2, 2), 2
    layouts = [axis, axis]
    if flags.get('shared_gradient_panels', False):
        layouts[axis] = 1
    if flags.get('shared_basis_panels', False):
        layouts[1-axis] = 1
    return tuple(layouts), axis


@lru_cache(maxsize=512)
def ownership(shape, layout, world, grid, block, rank):
    m, n = shape
    if layout == 3:
        return indices(m, block, grid, rank)
    r, c = rank // grid[1], rank % grid[1]
    if layout == 0:
        return range(*interval(m, rank, world)), range(n)
    if layout == 1:
        return range(m), range(*interval(n, rank, world))
    if layout == 2:
        return range(*interval(m, r, grid[0])), range(*interval(n, c, grid[1]))
    raise ValueError('Unknown SOAP layout')


def local_shape(shape, layout, world, grid, block, rank):
    return tuple(map(len, ownership(tuple(shape), layout, world, tuple(grid), block, rank)))


def _intersection(a, b):
    """Local indices of the common entries in two ascending ownership lists."""
    if isinstance(a, range) and isinstance(b, range):
        lo, hi = max(a.start, b.start), min(a.stop, b.stop)
        size = max(0, hi-lo)
        return slice(lo-a.start, lo-a.start+size), slice(lo-b.start, lo-b.start+size), size
    lookup = {v: i for i, v in enumerate(b)}
    pairs = [(i, lookup[v]) for i, v in enumerate(a) if v in lookup]
    x, y = zip(*pairs) if pairs else ((), ())
    return tuple(x), tuple(y), len(x)


@lru_cache(maxsize=256)
def _transfer_plan(shape, source, target, world, grid, block, rank):
    def intersection(src, dst):
        ar, ac = ownership(shape, source, world, grid, block, src)
        br, bc = ownership(shape, target, world, grid, block, dst)
        sr, dr, nr = _intersection(ar, br)
        sc, dc, nc = _intersection(ac, bc)
        return (sr, sc), (dr, dc), (nr, nc)
    send = [intersection(rank, dst) for dst in range(world)]
    recv = [intersection(src, rank) for src in range(world)]
    return send, recv


def _take(x, selectors):
    for axis, sel in enumerate(selectors):
        if isinstance(sel, slice):
            x = x.narrow(axis, sel.start, sel.stop-sel.start)
        else:
            x = x.index_select(axis, torch.tensor(sel, device=x.device, dtype=torch.long))
    return x


def _put(x, selectors, value):
    a, b = selectors
    if isinstance(a, slice) and isinstance(b, slice):
        x[a, b].copy_(value)
    else:
        def index(s):
            if isinstance(s, slice):
                return torch.arange(s.start, s.stop, device=x.device)
            return torch.tensor(s, device=x.device, dtype=torch.long)
        x[index(a)[:, None], index(b)[None, :]] = value


@torch.no_grad()
def redistribute(x, shape, source, target, *, world, grid, block, rank):
    """Direct all-to-all of unique intersections, not an all-gather."""
    if source == target:
        return x
    shape, grid = tuple(shape), tuple(grid)
    send_plan, recv_plan = _transfer_plan(shape, source, target, world, grid, block, rank)
    send_sizes = [s[2][0]*s[2][1] for s in send_plan]
    recv_sizes = [s[2][0]*s[2][1] for s in recv_plan]
    out = x.new_empty(local_shape(shape, target, world, grid, block, rank))
    send, recv = x.new_empty(sum(send_sizes)), x.new_empty(sum(recv_sizes))
    offset = 0
    for (src, _, dims), size in zip(send_plan, send_sizes):
        if size:
            send[offset:offset+size].view(dims).copy_(_take(x, src))
        offset += size
    dist.all_to_all_single(recv, send, recv_sizes, send_sizes)
    offset = 0
    for (_, dst, dims), size in zip(recv_plan, recv_sizes):
        if size:
            _put(out, dst, recv[offset:offset+size].view(dims))
        offset += size
    return out


def move(b, x, shape, source, target):
    return redistribute(x, shape, source, target, world=b.world, grid=b.grid,
                        block=b.block, rank=b.rank)


def panels(n, width, world):
    for owner in range(world):
        lo, hi = interval(n, owner, world)
        for start in range(lo, hi, width):
            yield start, min(start+width, hi), owner


# --- Original one-dimensional rotation (all flags off) ----------------

class TPRotation:
    """Original row/column-sharded rotation; preserves operation order."""
    path = 'baseline'
    shared_gradient = shared_basis = False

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


# --- Optional shared and batched one-dimensional rotations ------------

class PanelRotation:
    """1D path in logical row coordinates; column TP is its transpose.

    A is the basis along the gradient's sharded axis, B the other basis.
    A column ownership permits sharing the Gram's received gradient panels.
    B column ownership permits completing Adam tiles before returning B.
    """
    def __init__(self, b, width, flags, layouts):
        self.b, self.width, self.layouts = b, width, tuple(layouts)
        self.rank, self.world, self.axis = b.rank, b.world, b.axis
        self.a, self.d = b.shape[b.axis], b.shape[1-b.axis]
        self.moment_layout = b.axis
        self.shared_gradient = flags['shared_gradient_panels']
        self.shared_basis = flags['shared_basis_panels']
        self.batch = flags['batch_collectives']
        self.path = 'shared_1d' if self.shared_gradient or self.shared_basis else 'batched_1d'
        self.update_bases(*b.state['Q'])

    def update_bases(self, ql, qr):
        self.ql, self.qr = ql, qr
        self.A, self.B = (ql, qr) if self.axis == 0 else (qr, ql)

    def _logical(self, x):
        return x if self.axis == 0 else x.T

    def _batch_width(self, n):
        # At most half the matrix in a collective input, and no more than
        # four configured panels. The ordinary broadcast path covers tiny n.
        return min(self.width, n//(2*self.world), 4*self.width//self.world) if self.batch else 0

    def _bands(self, n, chunk):
        """Same relative offset in each owner's interval; pad uneven tails."""
        bounds = [interval(n, p, self.world) for p in range(self.world)]
        for off in range(0, max(hi-lo for lo, hi in bounds), chunk):
            yield [(lo+off, min(hi, lo+off+chunk), lo) for lo, hi in bounds]

    def _broadcasts(self, x, n, axis):
        """Yield global indices and a contiguous row- or column-panel."""
        chunk = self._batch_width(n)
        other = x.shape[1-axis]
        if not chunk:
            buffers = {}
            for start, stop, owner in panels(n, self.width, self.world):
                lo, _ = interval(n, owner, self.world)
                dims = (stop-start, other) if axis == 0 else (other, stop-start)
                if dims not in buffers:
                    buffers[dims] = x.new_empty(dims)
                packet = buffers[dims]
                if self.rank == owner:
                    packet.copy_(x.narrow(axis, start-lo, stop-start))
                dist.broadcast(packet, src=owner)
                yield start, stop, packet
            return
        # Pack column panels transposed so the all-gather buffer is contiguous.
        local = x if axis == 0 else x.T
        packet = x.new_zeros((chunk, other))
        gathered = x.new_empty((self.world*chunk, other))
        for band in self._bands(n, chunk):
            packet.zero_()
            s, e, lo = band[self.rank]
            if e > s:
                packet[:e-s].copy_(local[s-lo:e-lo])
            dist.all_gather_into_tensor(gathered, packet)
            for owner, (s, e, _) in enumerate(band):
                if e > s:
                    value = gathered[owner*chunk:owner*chunk+e-s]
                    yield s, e, value if axis == 0 else value.T

    def _reduce_rows(self, x, n, product):
        """Compute partial rows and sum directly into their final owner."""
        lo, hi = interval(n, self.rank, self.world)
        out = x.new_empty((hi-lo, x.shape[1]))
        chunk = self._batch_width(n)
        if not chunk:
            for s, e, owner in panels(n, self.width, self.world):
                partial = product(s, e)
                dist.reduce(partial, dst=owner)
                if self.rank == owner:
                    out[s-lo:e-lo].copy_(partial)
            return out
        packet = x.new_empty((self.world*chunk, x.shape[1]))
        result = x.new_empty((chunk, x.shape[1]))
        for band in self._bands(n, chunk):
            packet.zero_()
            for owner, (s, e, _) in enumerate(band):
                if e > s:
                    packet[owner*chunk:owner*chunk+e-s].copy_(product(s, e))
            dist.reduce_scatter_tensor(result, packet)
            s, e, _ = band[self.rank]
            if e > s:
                out[s-lo:e-lo].copy_(result[:e-s])
        return out

    def _left(self, x, forward):
        col = self.layouts[self.axis] == 1
        if forward == col:
            out = torch.zeros_like(x)
            for s, e, packet in self._broadcasts(x, self.a, 0):
                operand = self.A[s:e].T if forward else self.A[:, s:e]
                out.addmm_(operand, packet)
            return out
        if forward:
            return self._reduce_rows(x, self.a, lambda s, e: self.A[:, s:e].T @ x)
        return self._reduce_rows(x, self.a, lambda s, e: self.A[s:e] @ x)

    def _right(self, x, forward):
        col = self.layouts[1-self.axis] == 1
        accumulate = forward != col
        out = torch.zeros_like(x) if accumulate else torch.empty_like(x)
        for s, e, packet in self._broadcasts(self.B, self.d, int(col)):
            operand = packet if forward else packet.T
            if accumulate:
                out.addmm_(x[:, s:e], operand)
            else:
                out[:, s:e] = x @ operand
        return out

    def gradient_middle(self, gradient, beta):
        """Use each existing Gram gradient broadcast for Q_A.T @ G too."""
        if not self.shared_gradient:
            return None
        middle = torch.zeros_like(self._logical(gradient))

        def consume(start, stop, packet):
            middle.addmm_(self.A[start:stop].T, packet)

        # form_grams joins the producing stream before returning middle.
        self.b.form_grams(gradient, beta, panel_consumer=consume)
        return middle

    def rotate(self, x, direction):
        forward = direction == 'forward'
        y = self._logical(x)
        # Ordinary full rotations retain two GEMMs. No FP64 or full gather.
        return self._logical(self._right(self._left(y, forward), forward))

    def forward_from_middle(self, middle):
        return self._logical(self._right(middle, True))

    def fused_update(self, gradient, state, coef, middle, boundaries):
        """Broadcast one B column panel; use it for forward, Adam, reverse."""
        h = self._left(self._logical(gradient), True) if middle is None else middle
        m, v = self._logical(state['M']), self._logical(state['V'])
        k = torch.zeros_like(h)
        diagnostics = [torch.empty_like(h) for _ in range(4)] if boundaries else [None]*4
        for s, e, packet in self._broadcasts(self.B, self.d, 1):
            z = h @ packet
            mm, vv = m[:, s:e], v[:, s:e]
            c, denom, sqrt_v = adam_update(mm, vv, z, coef, boundaries)
            if boundaries:
                diagnostics[3][:, s:e].copy_(sqrt_v)
            k.addmm_(c, packet.T)
            if boundaries:
                for dest, value in zip(diagnostics[:3], (z, c, denom)):
                    dest[:, s:e].copy_(value)
        u = self._logical(self._left(k, False))
        return u, *(self._logical(x) if x is not None else None for x in diagnostics)


# --- Optional two-dimensional rotation --------------------------------

class GridGroups:
    """One set of subgroups per process grid, shared across parameters."""
    def __init__(self, grid, rank):
        pr, pc = grid
        self.r, self.c = divmod(rank, pc)
        self.row = self.col = None
        for i in range(pr):
            group = dist.new_group([i*pc+j for j in range(pc)])
            if i == self.r:
                self.row = group
        for j in range(pc):
            group = dist.new_group([i*pc+j for i in range(pr)])
            if j == self.c:
                self.col = group

    def close(self):
        dist.destroy_process_group(self.row)
        dist.destroy_process_group(self.col)


def _intersect_panels(n, width, rows, cols):
    """Panel boundaries agree with both grid axes, including uneven shards."""
    cuts = sorted({0, n, *(interval(n, r, rows)[1] for r in range(rows)),
                   *(interval(n, c, cols)[1] for c in range(cols))})
    for a, b in zip(cuts, cuts[1:]):
        for s in range(a, b, width):
            e = min(s+width, b)
            r = next(i for i in range(rows) if interval(n, i, rows)[1] > s)
            c = next(i for i in range(cols) if interval(n, i, cols)[1] > s)
            yield s, e, r, c


class GridRotation:
    """2D dense products with subgroup broadcasts/reductions.

    Keep Q and Adam state in uniquely owned 2D tiles between steps. Only G
    and U cross the native/2D boundary on ordinary updates. Transposed GEMMs
    use subgroup reductions instead of transposing or duplicating Q storage.
    """
    layouts = (2, 2)
    moment_layout = 2
    shared_gradient = shared_basis = False
    path = 'grid_2d'

    def __init__(self, b, width, groups):
        self.b, self.width, self.groups = b, width, groups
        self.pr, self.pc = b.grid
        self.r, self.c = groups.r, groups.c
        self.update_bases(*b.state['Q'])

    def update_bases(self, ql, qr):
        self.ql, self.qr = ql, qr

    def _broadcast(self, ref, piece, dims, owner, row, buffers):
        key = (row, dims)
        if key not in buffers:
            buffers[key] = ref.new_empty(dims)
        packet = buffers[key]
        if piece is not None:
            packet.copy_(piece)
        dist.broadcast(packet, src=owner, group=self.groups.row if row else self.groups.col)
        return packet

    def _mm(self, a, b, k):
        """SUMMA for nontransposed tile operands, contraction dimension k."""
        out = a.new_zeros((a.shape[0], b.shape[1]))
        buffers = {}
        for s, e, r, c in _intersect_panels(k, self.width, self.pr, self.pc):
            ar = interval(k, c, self.pc)[0]
            br = interval(k, r, self.pr)[0]
            left = self._broadcast(a, a[:, s-ar:e-ar] if self.c == c else None,
                                   (a.shape[0], e-s), self.r*self.pc+c, True, buffers)
            right = self._broadcast(b, b[s-br:e-br] if self.r == r else None,
                                    (e-s, b.shape[1]), r*self.pc+self.c, False, buffers)
            out.addmm_(left, right)
        return out

    def _left_t(self, a, x, n):
        """A.T @ X: broadcast A columns along rows, sum along columns."""
        lo, hi = interval(n, self.r, self.pr)
        out = x.new_empty((hi-lo, x.shape[1]))
        buffers = {}
        for s, e, r, c in _intersect_panels(n, self.width, self.pr, self.pc):
            offset = interval(n, c, self.pc)[0]
            packet = self._broadcast(a, a[:, s-offset:e-offset] if self.c == c else None,
                                     (a.shape[0], e-s), self.r*self.pc+c, True, buffers)
            partial = packet.T @ x
            dist.reduce(partial, dst=r*self.pc+self.c, group=self.groups.col)
            if self.r == r:
                out[s-lo:e-lo].copy_(partial)
        return out

    def _right_t(self, x, b, n):
        """X @ B.T: broadcast B rows along columns, sum along rows."""
        lo, hi = interval(n, self.c, self.pc)
        out = x.new_empty((x.shape[0], hi-lo))
        buffers = {}
        for s, e, r, c in _intersect_panels(n, self.width, self.pr, self.pc):
            offset = interval(n, r, self.pr)[0]
            packet = self._broadcast(b, b[s-offset:e-offset] if self.r == r else None,
                                     (e-s, b.shape[1]), r*self.pc+self.c, False, buffers)
            partial = x @ packet.T
            dist.reduce(partial, dst=self.r*self.pc+c, group=self.groups.row)
            if self.c == c:
                out[:, s-lo:e-lo].copy_(partial)
        return out

    def rotate(self, x, direction):
        m, n = self.b.shape
        if direction == 'forward':
            tile = move(self.b, x, (m, n), self.b.axis, 2)
            return self._mm(self._left_t(self.ql, tile, m), self.qr, n)
        tile = self._right_t(self._mm(self.ql, x, m), self.qr, n)
        return move(self.b, tile, (m, n), 2, self.b.axis)


# --- Rotation installation and local moment ownership -----------------

def install_rotation(b, state, width, flags, *, restored=False):
    layouts, moment_layout = layout_spec(b.shape, b.axis, b.grid, flags)
    if not restored and b._delivery_plans is not None:
        # Both bases arrived in their final column ownership.
        b.grams[b.axis] = b._deliver_bc(b.grams[b.axis], b.shape[b.axis], 0)
        b.native_gram = True
    elif not restored:
        for side, n in enumerate(b.shape):
            b.state['Q'][side] = move(b, b.state['Q'][side], (n, n), b.axis, layouts[side])
        if flags['defer_gram_redistribution']:
            n = b.shape[b.axis]
            b.grams[b.axis] = move(b, b.grams[b.axis], (n, n), 3, 0)
            b.native_gram = True
        if moment_layout == 2:
            dims = local_shape(b.shape, 2, b.world, b.grid, b.block, b.rank)
            # Bootstrap moments are zero; allocate the chosen shard directly.
            for key in ('M', 'V'):
                state[key] = state[key].new_zeros(dims)

    b.basis_layouts, b.moment_layout = layouts, moment_layout
    if moment_layout == 2:
        grid = tuple(b.grid)
        if grid not in b._ordinary_groups:
            b._ordinary_groups[grid] = GridGroups(grid, b.rank)
        b.rotation = GridRotation(b, width, b._ordinary_groups[grid])
    elif any(flags[k] for k in ('shared_gradient_panels', 'shared_basis_panels', 'batch_collectives')):
        b.rotation = PanelRotation(b, width, flags, layouts)
    else:
        b.rotation = TPRotation(*b.state['Q'], b.shape, b.axis, width)


def native_moment(b, x):
    layout = getattr(b, 'moment_layout', b.axis)
    return move(b, x, b.shape, layout, b.axis)

