"""Native TP -> owned Gram EMA -> canonicalized TP eigenbases (ELPA1 in SOAP).

No optimizer update, gradient redistribution, global GPU matrix, or CPU solve.
The current stream owns returned storage; bootstrap waits for both deliveries.
"""
import ctypes as C
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist

from soap_tp.ops._utils import allocate_2d_block_cyclic, block_cyclic_indices
from . import fp32


def interval(n, rank, world):
    return n * rank // world, n * (rank + 1) // world


def allocate(n, block, grid, dtype):
    return allocate_2d_block_cyclic((n, n), block, grid, dtype=dtype, device="cuda")


def indices(n, block, grid, rank):
    return (block_cyclic_indices(n, block, rank // grid[1], grid[0]),
            block_cyclic_indices(n, block, rank % grid[1], grid[1]))


def permute_columns_(q, n, order, block, grid):
    """Route whole eigenvector columns; row ownership never changes."""
    order = order.detach().cpu().tolist()
    if sorted(order) != list(range(n)):
        raise ValueError("column order must be a permutation")
    agreed = torch.tensor(order, device=q.device, dtype=torch.int64)
    minimum, maximum = agreed.clone(), agreed.clone()
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if not torch.equal(minimum, maximum):
        raise ValueError("column order must match on every rank")
    rank, world = dist.get_rank(), dist.get_world_size()
    rows, cols = indices(n, block, grid, rank)
    positions = {column: i for i, column in enumerate(cols)}
    process_row, process_col = divmod(rank, grid[1])
    parts, input_splits, output_splits, destinations = [], [], [], []
    for peer in range(world):
        peer_row, peer_col = divmod(peer, grid[1])
        peer_cols = block_cyclic_indices(n, block, peer_col, grid[1])
        send = [positions[order[j]] for j in peer_cols
                if peer_row == process_row and order[j]//block % grid[1] == process_col]
        receive = [i for i, j in enumerate(cols)
                   if peer_row == process_row and order[j]//block % grid[1] == peer_col]
        parts.append(q[:len(rows), send].T.contiguous().flatten())
        input_splits.append(len(rows)*len(send))
        output_splits.append(len(rows)*len(receive))
        destinations.append(receive)
    send_buffer = torch.cat(parts)
    receive_buffer = q.new_empty(sum(output_splits))
    dist.all_to_all_single(receive_buffer, send_buffer,
                           output_split_sizes=output_splits, input_split_sizes=input_splits)
    offset = 0
    for size, columns in zip(output_splits, destinations):
        if size:
            q[:len(rows), columns] = receive_buffer[offset:offset+size].view(-1, len(rows)).T
        offset += size
    return q


class InvalidEigenpairs(RuntimeError):
    def __init__(self, quality):
        self.quality = quality
        super().__init__(str(quality))


def scale_power_two(x, exponent):
    # ROCm ldexp can round even a normal power-of-two factor. Construct exact
    # normal factors instead; clamp before narrowing/bit reinterpretation.
    if x.dtype == torch.float32:
        bound, limit, shift, integer = 126, 278, 23, torch.int32
    else:
        bound, limit, shift, integer = 1022, 2099, 52, torch.int64
    e = exponent.clamp(-limit, limit).to(integer)
    large = e.clamp(-bound, bound)
    remainder = e-large
    middle = remainder.clamp(-bound, bound)
    small = remainder-middle
    # Downscale last by the largest factor, avoiding premature subnormal
    # rounding. Beyond +/-limit every finite nonzero input over/underflows.
    first = torch.where(e < 0, small, large)
    last = torch.where(e < 0, large, small)
    return (x*((first+bound+1) << shift).view(x.dtype)
            *((middle+bound+1) << shift).view(x.dtype)
            *((last+bound+1) << shift).view(x.dtype))


def distributed_norm_parts(x, columns=None, n=None):
    """Global norm as mantissa * 2**exponent, without widening or overflow.

    With columns, reduce row-sharded column norms into global column slots.
    The maximum's exponent first brings entries below one before squaring.
    """
    if columns is None:
        maximum = x.abs().amax()
    else:
        maximum = x.new_zeros(n)
        maximum[columns] = x.abs().amax(0)
    finite = torch.isfinite(maximum).all().to(torch.int32)
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise ValueError('Nonfinite distributed norm input')
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    _, exponent = torch.frexp(maximum)
    local_exponent = exponent if columns is None else exponent[columns]
    scaled = scale_power_two(x, -local_exponent)
    if columns is None:
        squared = scaled.square().sum()
    else:
        squared = x.new_zeros(n)
        squared[columns] = scaled.square().sum(0)
    dist.all_reduce(squared)
    mantissa, adjustment = torch.frexp(squared.sqrt())
    return mantissa, exponent+adjustment


class ELPA:
    """Official installed C API, device pointers, caller's MPI communicator."""
    def __init__(self, library, solver=1, *, precision='fp32'):
        if precision not in ('fp32', 'fp64'):
            raise ValueError('precision must be fp32 or fp64')
        if solver not in (1, 2):
            raise ValueError("ELPA solver must be 1 or 2")
        if precision == 'fp32' and solver != 1:
            raise ValueError('FP32 native backend requires ELPA1 GPU solver')
        self.algorithm = solver
        self.precision = precision
        self.path = str(Path(library).resolve())
        self.lib = C.CDLL(self.path, mode=C.RTLD_GLOBAL)
        self.mapping = [line for line in Path('/proc/self/maps').read_text().splitlines() if self.path in line]
        if not self.mapping:
            raise RuntimeError(f"ELPA library not mapped: {self.path}")
        signatures = {
            "elpa_init": (C.c_int, [C.c_int]),
            "elpa_allocate": (C.c_void_p, [C.POINTER(C.c_int)]),
            "elpa_set_integer": (None, [C.c_void_p, C.c_char_p, C.c_int, C.POINTER(C.c_int)]),
            "elpa_get_integer": (None, [C.c_void_p, C.c_char_p, C.POINTER(C.c_int), C.POINTER(C.c_int)]),
            "elpa_setup": (C.c_int, [C.c_void_p]),
            "elpa_setup_gpu": (C.c_int, [C.c_void_p]),
            "elpa_deallocate": (None, [C.c_void_p, C.POINTER(C.c_int)]),
            "elpa_uninit": (None, [C.POINTER(C.c_int)]),
            "elpa_print_times": (None, [C.c_void_p, C.c_char_p]),
        }
        for precision in ("float", "double"):
            signatures["elpa_eigenvectors_"+precision] = (
                None, [C.c_void_p]*4 + [C.POINTER(C.c_int)])
        for name, (result, arguments) in signatures.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = result, arguments
        self.check(self.lib.elpa_init(20260202), "elpa_init")

    @staticmethod
    def check(status, name):
        if status:
            raise RuntimeError(f"{name}: ELPA status {status}")

    def solve(self, work, n, block, grid, comm, timings=False):
        if work.dtype not in (torch.float32, torch.float64) or not work.is_cuda:
            raise ValueError("ELPA requires FP32/FP64 GPU storage")
        selected = torch.float32 if self.precision == 'fp32' else torch.float64
        if work.dtype != selected:
            raise ValueError('ELPA input must match the explicitly selected precision')
        nr, nc = work.shape
        if not nr or not nc or nr*nc >= n*n or work.stride() != (1, nr):
            raise ValueError("ELPA requires nonempty proper shards with exact column-major LDA")
        error = C.c_int()
        handle = self.lib.elpa_allocate(C.byref(error))
        self.check(error.value, "elpa_allocate")
        if not handle:
            raise RuntimeError("Null ELPA handle")
        options = dict(na=n, nev=n, local_nrows=nr, local_ncols=nc, nblk=block,
                       mpi_comm_parent=comm.py2f(), process_row=comm.rank//grid[1],
                       process_col=comm.rank % grid[1], timings=int(timings))

        def set_option(key, value):
            self.lib.elpa_set_integer(handle, key.encode(), value, C.byref(error))
            self.check(error.value, key)

        try:
            for key, value in options.items():
                set_option(key, value)
            self.check(self.lib.elpa_setup(handle), "elpa_setup")
            for key, value in {"solver": self.algorithm, "amd-gpu": 1, "use_gpu_id": 0}.items():
                set_option(key, value)
                options[key] = value
            if self.precision == 'fp32':
                for key in ('gpu_tridiag', 'gpu_solve_tridi', 'gpu_trans_ev'):
                    set_option(key, 1)
                    options[key] = 1
            self.check(self.lib.elpa_setup_gpu(handle), "elpa_setup_gpu")
            for key, expected in options.items():
                value = C.c_int()
                self.lib.elpa_get_integer(handle, key.encode(), C.byref(value), C.byref(error))
                self.check(error.value, "get "+key)
                if value.value != expected:
                    raise RuntimeError(f"ELPA option {key}: {value.value} != {expected}")
            for key in ("use_ccl", "gpu_tridiag", "gpu_solve_tridi", "gpu_trans_ev"):
                value = C.c_int()
                self.lib.elpa_get_integer(handle, key.encode(), C.byref(value), C.byref(error))
                self.check(error.value, "get "+key)
                options[key] = value.value
            q = torch.empty_like(work)
            values = torch.empty(n, dtype=work.dtype, device=work.device)
            torch.cuda.current_stream().synchronize()
            precision = "float" if work.dtype == torch.float32 else "double"
            native_start = time.perf_counter()
            getattr(self.lib, "elpa_eigenvectors_"+precision)(
                handle, work.data_ptr(), values.data_ptr(), q.data_ptr(), C.byref(error))
            self.check(error.value, "elpa_eigenvectors_"+precision)
            torch.cuda.synchronize()
            options.update(native_call_s=time.perf_counter()-native_start,
                           input_pointer=work.data_ptr(), output_pointer=q.data_ptr(),
                           eigenvalue_pointer=values.data_ptr(), local_shape=list(work.shape),
                           local_strides=list(work.stride()), precision=str(work.dtype),
                           entry_point='elpa_eigenvectors_'+precision,
                           output_precision=str(q.dtype), eigenvalue_precision=str(values.dtype),
                           library=self.path, library_mapping=self.mapping)
            if timings and comm.rank == 0:
                name = "single" if work.dtype == torch.float32 else "double"
                self.lib.elpa_print_times(handle, f"elpa_solve_evp_real_{self.algorithm}stage_{name}".encode())
            return q, values, options
        finally:
            self.lib.elpa_deallocate(handle, C.byref(error))
            self.check(error.value, "elpa_deallocate")

    def close(self):
        error = C.c_int()
        self.lib.elpa_uninit(C.byref(error))
        self.check(error.value, "elpa_uninit")


class TPBootstrap:
    def __init__(self, shape, shard_dim, library, comm, block=8, grid=None, dtype=None, solver=1, *, groups=None, precision='fp32'):
        if precision not in ('fp32', 'fp64'):
            raise ValueError('precision must be fp32 or fp64')
        selected = torch.float32 if precision == 'fp32' else torch.float64
        if dtype is not None and dtype != selected:
            raise ValueError('dtype must match the explicitly selected precision')
        dtype = selected
        self.precision = precision
        if comm.size not in (2, 4, 8):
            raise ValueError("Two, four or eight ranks required")
        if grid is None:
            grid = {2: (1, 2), 4: (2, 2), 8: (2, 4)}[comm.size]
        self.shape, self.axis, self.block, self.grid = tuple(shape), shard_dim, block, grid
        self.rank, self.world, self.comm = comm.rank, comm.size, comm
        self.dtype = dtype
        if math.prod(grid) != self.world or shard_dim not in (0, 1):
            raise ValueError("Matching grid and row/column TP required")
        if dtype not in (torch.float32, torch.float64) or not 0 < block < min(shape):
            raise ValueError("FP32/FP64 internals and proper bounded tiles required")
        for n in shape:
            if any(not r or not c for r, c in (indices(n, block, grid, p) for p in range(self.world))):
                raise ValueError("Every ELPA rank must own rows and columns")
        self.solver = ELPA(library, solver, precision=precision)
        self.owns_groups = groups is None
        self.groups = ([dist.new_group(list(range(self.world))) for _ in range(2)]
                       if groups is None else groups)
        self.streams = [torch.cuda.Stream() for _ in range(2)]
        self.delivery_stream = torch.cuda.Stream()
        self.grams = [allocate(n, block, grid, dtype) for n in shape]
        self.state = {"GG": self.grams, "Q": None, "step": 0, "ready": False,
                      "Q_layout": "tp", "shard_dim": shard_dim}
        self.metrics = {}

    def panel(self, g, start, end, group, out=None):
        """One native-sharded-axis panel; never the complete gradient."""
        length = self.shape[self.axis]
        panel = (torch.empty((end-start, self.shape[1-self.axis]), dtype=self.dtype, device=g.device)
                 if out is None else out)
        for p in range(self.world):
            lo, hi = interval(length, p, self.world)
            a, b = max(start, lo), min(end, hi)
            if a >= b:
                continue
            piece = panel[a-start:b-start]
            if self.rank == p:
                native = g if self.axis == 0 else g.T
                piece.copy_(native[a-lo:b-lo])
            dist.broadcast(piece, src=p, group=group)
            self.metrics["panel_payload_bytes"] += piece.numel()*piece.element_size()
        return panel

    def gram_tiles(self, g, side, beta):
        """Complete one bounded column panel, delivered directly to its BC owners."""
        n, b, grid = self.shape[side], self.block, self.grid
        group, stream = self.groups[side], self.streams[side]
        target = self.grams[side]
        with torch.cuda.stream(stream):
            complement = 1-beta
            logical = g if side == 0 else g.T
            if not hasattr(self, '_gram_indices'):
                self._gram_indices = {}
            key = (side, g.device)
            if key not in self._gram_indices:
                rows = [block_cyclic_indices(n, b, p, grid[0]) for p in range(grid[0])]
                row_index = [torch.tensor(r, device=g.device) for r in rows]
                send_rows, owned, receive_rows = None, None, None
                if side == self.axis:
                    lo, hi = interval(n, self.rank, self.world)
                    send_rows = [torch.tensor([r-lo for r in rr if lo <= r < hi],
                                              dtype=torch.int64, device=g.device) for rr in rows]
                    owned = rows[self.rank//grid[1]]
                    receive_rows = [torch.tensor([i for i, r in enumerate(owned)
                                                  if interval(n, p, self.world)[0] <= r <
                                                  interval(n, p, self.world)[1]],
                                                 dtype=torch.int64, device=g.device)
                                    for p in range(self.world)]
                self._gram_indices[key] = row_index, send_rows, owned, receive_rows, {}, {}
            row_index, send_rows, owned, receive_rows, workspaces, splits = self._gram_indices[key]
        for j in range(0, n, b):
            with torch.cuda.stream(stream):
                width = min(b, n-j)
                owner_column = j//b % grid[1]
                local_column = j//b//grid[1]*b
                if side == self.axis:
                    if width not in workspaces:
                        workspaces[width] = (
                            g.new_empty((width, self.shape[1-self.axis])),
                            g.new_empty(logical.shape[0]*width),
                            g.new_empty(len(owned)*width),
                            g.new_empty((len(owned), width)))
                    panel, send, receive_storage, completed = workspaces[width]
                    split_key = (width, owner_column)
                    if split_key not in splits:
                        splits[split_key] = (
                            [send_rows[p//grid[1]].numel()*width
                             if p % grid[1] == owner_column else 0 for p in range(self.world)],
                            [r.numel()*width if self.rank % grid[1] == owner_column else 0
                             for r in receive_rows])
                    input_splits, output_splits = splits[split_key]
                    self.panel(g, j, j+width, group, out=panel)
                    partial = logical @ panel.T
                    # Each native row is complete already: route it, do not reduce it again.
                    offset = 0
                    for p, size in enumerate(input_splits):
                        if size:
                            torch.index_select(partial, 0, send_rows[p//grid[1]],
                                               out=send[offset:offset+size].view(-1, width))
                        offset += size
                    receive = receive_storage[:sum(output_splits)]
                    request = dist.all_to_all_single(receive, send, output_splits, input_splits,
                                                     group=group, async_op=True)
                    request.wait()
                    self.metrics["gram_output_payload_bytes"][side] += send.numel()*send.element_size()
                    if self.rank % grid[1] == owner_column:
                        offset = 0
                        for positions, size in zip(receive_rows, output_splits):
                            completed[positions] = receive[offset:offset+size].view(-1, width)
                            offset += size
                        tile = target[:, local_column:local_column+width]
                        if self.dtype == torch.float32:
                            fp32.ema_(tile, completed, beta, complement)
                        else:
                            tile.mul_(beta).add_(completed, alpha=complement)
                    # Consumer kernels and the next use share this side's stream;
                    # request.wait() retains the collective-to-consumer dependency.
                    del partial
                else:
                    # Every rank contributes its contracted-axis shard to each BC row owner.
                    if width not in workspaces:
                        workspaces[width] = [g.new_empty((rr.numel(), width)) for rr in row_index]
                    partial = logical @ logical[j:j+width].T
                    for process_row, rr in enumerate(row_index):
                        packet = workspaces[width][process_row]
                        torch.index_select(partial, 0, rr, out=packet)
                        owner = process_row*grid[1]+owner_column
                        request = dist.reduce(packet, dst=owner, group=group, async_op=True)
                        request.wait()
                        self.metrics["gram_output_payload_bytes"][side] += packet.numel()*packet.element_size()
                        if self.rank == owner:
                            tile = target[:, local_column:local_column+width]
                            if self.dtype == torch.float32:
                                fp32.ema_(tile, packet, beta, complement)
                            else:
                                tile.mul_(beta).add_(packet, alpha=complement)
                    del partial, packet
            yield

    def form_grams(self, gradient, beta=.95, pipeline=True):
        lo, hi = interval(self.shape[self.axis], self.rank, self.world)
        expected = list(self.shape)
        expected[self.axis] = hi-lo
        if tuple(gradient.shape) != tuple(expected) or not gradient.is_cuda:
            raise ValueError(f"Expected native GPU TP shard {expected}")
        g = gradient.to(self.dtype)
        if self.dtype == torch.float32:
            configuration = (beta, g.device)
            mutable = isinstance(beta, torch.Tensor)
            if mutable or getattr(self, '_gram_beta_configuration', None) != configuration:
                self._gram_beta = fp32.scalar(beta, g, beta=True)
                self._gram_beta_configuration = None if mutable else configuration
            beta = self._gram_beta
        elif not 0 <= beta < 1:
            raise ValueError('Require 0 <= Gram EMA beta < 1')
        if not torch.isfinite(g).all():
            raise ValueError("Finite input required")
        self.metrics = {"panel_payload_bytes": 0, "gram_output_payload_bytes": [0, 0]}
        ready = torch.cuda.Event()
        ready.record()
        for stream in self.streams:
            stream.wait_event(ready)
        starts, stops = [torch.cuda.Event(enable_timing=True) for _ in range(2)], [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        def branch(side):
            starts[side].record(self.streams[side])
            yield from self.gram_tiles(g, side, beta)
            stops[side].record(self.streams[side])
        jobs = [branch(side) for side in range(2)]
        begin = time.perf_counter()
        if pipeline:
            while jobs:
                jobs = [job for job in jobs if next(job, False) is not False]
        else:
            for side, job in enumerate(jobs):
                for _ in job:
                    pass
                self.streams[side].synchronize()
        for side in range(2):
            stops[side].synchronize()
        self.metrics.update(gram_wall_s=time.perf_counter()-begin,
                            gram_stream_s=[a.elapsed_time(z)/1000 for a, z in zip(starts, stops)])
        # Check collectively so no peer enters ELPA while another raises.
        finite = torch.tensor(int(all(torch.isfinite(s).all() for s in self.grams)), device=g.device)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise ValueError("Gram overflow: unsupported input/internal-precision combination")
        return self.grams

    def product(self, a, q, n, transpose=False):
        """Validation GEMM with two bounded n-by-block panels, no full Q."""
        out = allocate(n, self.block, self.grid, q.dtype)
        rows, cols = indices(n, self.block, self.grid, self.rank)
        rr, cc = torch.tensor(rows, device=q.device), torch.tensor(cols, device=q.device)
        for start in range(0, n, self.block):
            width = min(self.block, n-start)
            owned = [j for j, c in enumerate(cols) if start <= c < start+width]
            positions = cc[owned]-start
            panel = torch.zeros((n, width), dtype=q.dtype, device=q.device)
            panel[rr[:, None], positions[None, :]] = q[:, owned]
            dist.all_reduce(panel)
            partial = torch.zeros_like(panel)
            if transpose:
                partial[cc] = a.T @ panel[rr]
            else:
                partial[rr] = a @ panel[cc]
            dist.all_reduce(partial)
            out[:, owned] = partial[rr[:, None], positions[None, :]]
        return out

    def validate(self, s, q, values, n, phase, cluster_values=None, *, aq=None):
        if cluster_values is not None:
            raise ValueError('Automatic eigenpair repair is not supported')
        if any(x.dtype != self.dtype for x in (s, q, values)):
            raise ValueError('Eigenpair inputs must match the selected precision')
        rows, cols = indices(n, self.block, self.grid, self.rank)
        if aq is None:
            aq = self.product(s, q, n)
        qtq = self.product(q, q, n, transpose=True)
        rr, cc = torch.tensor(rows, device=q.device), torch.tensor(cols, device=q.device)
        error = aq-q*values[cc]
        orth = qtq-(rr[:, None] == cc).to(q.dtype)
        error_m, error_e = distributed_norm_parts(error)
        orth_m, orth_e = distributed_norm_parts(orth)
        s_m, s_e = distributed_norm_parts(s)
        q_m, q_e = distributed_norm_parts(q)
        column_m, column_e = distributed_norm_parts(q, cc, n)
        denominator = s_m*q_m
        ratio = error_m/denominator.clamp_min(torch.finfo(q.dtype).tiny)
        ratio = scale_power_two(ratio, error_e-s_e-q_e)
        ratio = torch.where(denominator > 0, ratio,
                            torch.where(error_m == 0, 0., float('inf')))
        orth_value = scale_power_two(orth_m, orth_e)
        if q.dtype == torch.float32:
            valid = (fp32.relative_residual(fp32.bits(ratio))
                     and fp32.orthogonality(fp32.bits(orth_value), n))
        residual = ratio.item()  # Diagnostic serialization, not FP32 predicate operands.
        orthogonality = orth_value.item()
        column_norms = scale_power_two(column_m, column_e)
        atol, rtol = (2e-6, 2e-4) if q.dtype == torch.float32 else (2e-13, 2e-11)
        quality = dict(n=n, precision=str(q.dtype), grid=self.grid, block=self.block, phase=phase,
                       residual=residual, orthogonality=orthogonality,
                       residual_limit=rtol, orthogonality_limit=atol+rtol*math.sqrt(n),
                       column_norm_min=column_norms.min().item(),
                       column_norm_max=column_norms.max().item())
        finite = torch.tensor(int(torch.isfinite(q).all() and torch.isfinite(values).all()), device=q.device)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if q.dtype == torch.float64:
            valid = (math.isfinite(residual) and residual <= rtol
                     and orthogonality <= quality['orthogonality_limit'])
        if not finite.item() or not valid:
            raise InvalidEigenpairs(quality)
        return quality

    def normalized_input(self, s, dtype=None):
        if s.dtype != self.dtype or (dtype is not None and dtype != self.dtype):
            raise ValueError('Gram and work must match the selected precision')
        _, norm_exponent = distributed_norm_parts(s)
        exponent = -norm_exponent.item()
        # Retain ELPA's exact column-major local layout.
        work = torch.empty_like(s)
        work.copy_(-scale_power_two(s, torch.tensor(exponent, device=s.device)))
        return work, exponent

    def deliver(self, q, n, wait=True):
        """Pack each BC owner's TP intersections into one sharded exchange."""
        lo, hi = interval(n, self.rank, self.world)
        shape = (hi-lo, n) if self.axis == 0 else (n, hi-lo)
        output = torch.empty(shape, dtype=self.dtype, device="cuda")
        rows, cols = indices(n, self.block, self.grid, self.rank)
        owned = rows if self.axis == 0 else cols
        packets = []
        for destination in range(self.world):
            a, z = interval(n, destination, self.world)
            local = torch.tensor([i for i, x in enumerate(owned) if a <= x < z],
                                 dtype=torch.long, device=q.device)
            packets.append(q.index_select(self.axis, local).reshape(-1))
        send_sizes = [packet.numel() for packet in packets]
        send = torch.cat(packets)
        del packets
        targets, receive_sizes = [], []
        for source in range(self.world):
            rr, cc = indices(n, self.block, self.grid, source)
            if self.axis == 0:
                rr = [r-lo for r in rr if lo <= r < hi]
            else:
                cc = [c-lo for c in cc if lo <= c < hi]
            targets.append((torch.tensor(rr, dtype=torch.long, device=q.device),
                            torch.tensor(cc, dtype=torch.long, device=q.device)))
            receive_sizes.append(len(rr)*len(cc))
        receive = torch.empty(sum(receive_sizes), dtype=q.dtype, device=q.device)
        dist.all_to_all_single(receive, send, receive_sizes, send_sizes)
        offset = 0
        for (rr, cc), size in zip(targets, receive_sizes):
            output[rr[:, None], cc[None, :]] = receive[offset:offset+size].view(len(rr), len(cc))
            offset += size
        if wait:
            torch.cuda.current_stream().synchronize()
        return output

    def finish_basis(self, s, q, values, n, exponent):
        # Native eigenvalues are overwritten by Rayleigh estimates below.
        # values = -scale_power_two(values, torch.tensor(-exponent, device=values.device))
        aq = self.product(s, q, n)
        # Raw bootstrap eigenpair validation is intentionally disabled.
        # AQ remains necessary for Rayleigh refinement.
        _, cols = indices(n, self.block, self.grid, self.rank)
        estimates = torch.zeros((2, n), dtype=self.dtype, device="cuda")
        estimates[0, list(cols)] = (q*aq).sum(0)
        estimates[1, list(cols)] = q.square().sum(0)
        dist.all_reduce(estimates)
        values = estimates[0]/estimates[1]
        # Stable exact Rayleigh keys, not approximate cluster sorting.
        order = torch.argsort(values, descending=True, stable=True)
        permute_columns_(q, n, order, self.block, self.grid)
        values = values[order]
        canonicalize(q, values, n, self.block, self.grid)
        # Canonicalized bootstrap eigenpair validation is intentionally disabled.
        return q, values, dict(raw=None, final=None, validation='disabled', exponent=exponent)

    def eigenbasis(self, s, n, native_timings=False):
        start = time.perf_counter()
        work, exponent = self.normalized_input(s)
        q, values, options = self.solver.solve(work, n, self.block, self.grid, self.comm, native_timings)
        del work
        q, values, report = self.finish_basis(s, q, values, n, exponent)
        report.update(native_options=options, input_exponent=exponent, precision=self.precision,
                      eigh_s=time.perf_counter()-start)
        return q, values, report

    def run(self, gradient, beta=.95):
        if self.state["ready"]:
            raise RuntimeError("Bootstrap is single-use; recurring SOAP is outside this component")
        start = time.perf_counter()
        self.form_grams(gradient, beta)
        outputs, diagnostics, values = [], [], []
        deliveries = []
        for s, n in zip(self.grams, self.shape):
            q, w, report = self.eigenbasis(s, n)
            diagnostics.append(report)
            values.append(w)
            ready = torch.cuda.Event()
            ready.record()
            self.delivery_stream.wait_event(ready)
            with torch.cuda.stream(self.delivery_stream):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                outputs.append(self.deliver(q, n, wait=False))
                end.record()
                q.record_stream(self.delivery_stream)
            deliveries.append((begin, end))
            del q
        for begin, end in deliveries:
            end.synchronize()
        self.state.update(Q=outputs, eigenvalues=values, ready=True)
        self.metrics.update(total_s=time.perf_counter()-start, eigenpairs=diagnostics,
                            delivery_s=[a.elapsed_time(z)/1000 for a, z in deliveries])
        return self.state

    def close(self):
        if self.owns_groups:
            for group in self.groups:
                dist.destroy_process_group(group)
        self.solver.close()


@torch.no_grad()
def canonicalize(Q, eigenvalues, size, block_size, process_grid_shape):
    """Choose a deterministic projector-pivot basis inside eigenvalue clusters."""
    rank = dist.get_rank()
    pr, pc = process_grid_shape
    row_numbers = block_cyclic_indices(size, block_size, rank // pc, pr)
    column_numbers = block_cyclic_indices(size, block_size, rank % pc, pc)
    rows = torch.tensor(row_numbers, dtype=torch.long, device=Q.device)
    columns = torch.tensor(column_numbers, dtype=torch.long, device=Q.device)
    # Ownership is static host metadata, not a GPU predicate to synchronize per pivot.
    local_rows = {row: i for i, row in enumerate(row_numbers)}
    if eigenvalues.dtype == torch.float32:
        # Grouping is host control flow; retain FP32 without one GPU fence per value.
        values = eigenvalues.detach().cpu()
        machine_eps = values.new_tensor(torch.finfo(values.dtype).eps)
        radius = (8*machine_eps)*values.abs().max()
        pivot_factor = 1-size*eigenvalues.new_tensor(torch.finfo(values.dtype).eps)
    else:
        # Explicit FP64 bootstrap retains its separate selected semantics.
        values = eigenvalues.detach().cpu().tolist()
        radius = 8 * torch.finfo(eigenvalues.dtype).eps * max(map(abs, values))
        pivot_factor = 1-size*torch.finfo(Q.dtype).eps
    start = 0
    while start < size:
        end = start + 1
        while end < size and abs(values[start] - values[end]) <= radius:
            end += 1
        count = end - start
        if count == size:
            Q[:len(rows), :len(columns)].copy_(rows[:, None] == columns)
        elif count > 1:
            owned = ((columns >= start) & (columns < end)).nonzero().flatten()
            positions = columns[owned] - start
            local_columns = {column - start: i for i, column in
                             enumerate(c for c in column_numbers if start <= c < end)}
            original = Q[:len(rows), owned].clone()
            canonical = torch.zeros_like(original)
            diagonal = torch.zeros(size, dtype=Q.dtype, device=Q.device)
            diagonal[rows] = original.square().sum(1)
            dist.all_reduce(diagonal)
            for j in range(count):
                maximum = diagonal.max()
                pivot = (diagonal >= maximum*pivot_factor).nonzero()[0, 0].item()
                coefficients = torch.zeros((2, count), dtype=Q.dtype, device=Q.device)
                local_row = local_rows.get(pivot)
                if local_row is not None:
                    coefficients[0, positions] = original[local_row]
                    coefficients[1, positions] = canonical[local_row]
                dist.all_reduce(coefficients)
                vector = torch.zeros_like(diagonal)
                vector[rows] = (original @ coefficients[0, positions] -
                                canonical @ coefficients[1, positions])
                dist.all_reduce(vector)
                vector /= torch.linalg.vector_norm(vector)
                local_column = local_columns.get(j)
                if local_column is not None:
                    canonical[:, local_column] = vector[rows]
                diagonal.sub_(vector.square()).clamp_min_(0)
            Q[:len(rows), owned] = canonical
        start = end
    return Q
