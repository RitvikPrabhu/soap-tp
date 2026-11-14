"""Native TP -> owned Gram EMA -> validated TP eigenbases (ELPA1 in SOAP).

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


class ELPA:
    """Official installed C API, device pointers, caller's MPI communicator."""
    def __init__(self, library, solver=2):
        if solver not in (1, 2):
            raise ValueError("ELPA solver must be 1 or 2")
        self.algorithm = solver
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
    def __init__(self, shape, shard_dim, library, comm, block=8, grid=None, dtype=torch.float32, solver=2, *, groups=None):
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
        self.solver = ELPA(library, solver)
        self.owns_groups = groups is None
        self.groups = ([dist.new_group(list(range(self.world))) for _ in range(2)]
                       if groups is None else groups)
        self.streams = [torch.cuda.Stream() for _ in range(2)]
        self.delivery_stream = torch.cuda.Stream()
        self.grams = [allocate(n, block, grid, dtype) for n in shape]
        self.state = {"GG": self.grams, "Q": None, "step": 0, "ready": False,
                      "Q_layout": "tp", "shard_dim": shard_dim}
        self.metrics = {}

    def panel(self, g, start, end, group):
        """One native-sharded-axis panel; never the complete gradient."""
        length = self.shape[self.axis]
        panel = torch.empty((end-start, self.shape[1-self.axis]), dtype=self.dtype, device=g.device)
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
            logical = g if side == 0 else g.T
            rows = [block_cyclic_indices(n, b, p, grid[0]) for p in range(grid[0])]
            row_index = [torch.tensor(r, device=g.device) for r in rows]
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
        for j in range(0, n, b):
            with torch.cuda.stream(stream):
                width = min(b, n-j)
                owner_column = j//b % grid[1]
                local_column = j//b//grid[1]*b
                if side == self.axis:
                    panel = self.panel(g, j, j+width, group)
                    partial = logical @ panel.T
                    # Each native row is complete already: route it, do not reduce it again.
                    parts = [partial.index_select(0, send_rows[p//grid[1]])
                             if p % grid[1] == owner_column else partial.new_empty((0, width))
                             for p in range(self.world)]
                    send = torch.cat(parts).flatten()
                    input_splits = [part.numel() for part in parts]
                    output_splits = [r.numel()*width if self.rank % grid[1] == owner_column else 0
                                     for r in receive_rows]
                    receive = partial.new_empty(sum(output_splits))
                    request = dist.all_to_all_single(receive, send, output_splits, input_splits,
                                                     group=group, async_op=True)
                    request.wait()
                    self.metrics["gram_output_payload_bytes"][side] += send.numel()*send.element_size()
                    if self.rank % grid[1] == owner_column:
                        completed = partial.new_empty((len(owned), width))
                        offset = 0
                        for positions, size in zip(receive_rows, output_splits):
                            completed[positions] = receive[offset:offset+size].view(-1, width)
                            offset += size
                        target[:, local_column:local_column+width].mul_(beta).add_(completed, alpha=1-beta)
                        del completed
                    del panel, partial, parts, send, receive
                else:
                    # Every rank contributes its contracted-axis shard to each BC row owner.
                    partial = logical @ logical[j:j+width].T
                    for process_row, rr in enumerate(row_index):
                        packet = partial.index_select(0, rr)
                        owner = process_row*grid[1]+owner_column
                        request = dist.reduce(packet, dst=owner, group=group, async_op=True)
                        request.wait()
                        self.metrics["gram_output_payload_bytes"][side] += packet.numel()*packet.element_size()
                        if self.rank == owner:
                            target[:, local_column:local_column+width].mul_(beta).add_(packet, alpha=1-beta)
                    del partial, packet
            yield

    def form_grams(self, gradient, beta=.95, pipeline=True):
        lo, hi = interval(self.shape[self.axis], self.rank, self.world)
        expected = list(self.shape)
        expected[self.axis] = hi-lo
        if tuple(gradient.shape) != tuple(expected) or not gradient.is_cuda:
            raise ValueError(f"Expected native GPU TP shard {expected}")
        if not 0 <= beta < 1:
            raise ValueError("Require 0 <= Gram EMA beta < 1")
        g = gradient.to(self.dtype)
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
        rows, cols = indices(n, self.block, self.grid, self.rank)
        if aq is None:
            aq = self.product(s, q, n)
        qtq = self.product(q, q, n, transpose=True)
        rr, cc = torch.tensor(rows, device=q.device), torch.tensor(cols, device=q.device)
        error = aq-q*values[cc]
        orth = qtq-(rr[:, None] == cc).to(q.dtype)
        norms = torch.stack([error.double().square().sum(), orth.double().square().sum(),
                             s.double().square().sum(), q.double().square().sum()])
        dist.all_reduce(norms)
        column_norms = torch.zeros(n, dtype=torch.float64, device=q.device)
        column_norms[cc] = q.double().square().sum(0)
        dist.all_reduce(column_norms)
        residual = (norms[0].sqrt()/(norms[2].sqrt()*norms[3].sqrt()).clamp_min(torch.finfo(torch.float64).tiny)).item()
        orthogonality = norms[1].sqrt().item()
        atol, rtol = (2e-6, 2e-4) if q.dtype == torch.float32 else (2e-13, 2e-11)
        quality = dict(n=n, precision=str(q.dtype), grid=self.grid, block=self.block, phase=phase,
                       residual=residual, orthogonality=orthogonality,
                       residual_limit=rtol, orthogonality_limit=atol+rtol*math.sqrt(n),
                       column_norm_min=column_norms.min().sqrt().item(),
                       column_norm_max=column_norms.max().sqrt().item())
        finite = torch.tensor(int(torch.isfinite(q).all() and torch.isfinite(values).all()), device=q.device)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if cluster_values is not None and orthogonality > quality["orthogonality_limit"]:
            eligibility = dict(eligible=False, reason="Nonfinite or inaccurate native eigenpairs")
            if finite.item() and math.isfinite(residual) and residual <= rtol:
                clusters = eigenvalue_clusters(cluster_values)
                labels = torch.arange(n, device=q.device)
                repeated = torch.zeros(n, dtype=torch.bool, device=q.device)
                for first, last in clusters:
                    labels[first:last] = first
                    repeated[first:last] = True
                cross = labels[rr[:, None]] != labels[cc]
                singleton = (rr[:, None] == cc) & ~repeated[rr[:, None]]
                defects = torch.stack([(orth*cross).square().sum(),
                                       (orth*singleton).square().sum()])
                dist.all_reduce(defects)
                column_errors = torch.zeros(n, dtype=torch.float64, device=q.device)
                column_errors[cc] = error.double().square().sum(0)
                dist.all_reduce(column_errors)
                worst_residual = (column_errors.sqrt()/(
                    norms[2].sqrt()*column_norms.sqrt()).clamp_min(torch.finfo(torch.float64).tiny)).max().item()
                cross_error, singleton_error = defects.sqrt().tolist()
                eligible = bool(clusters) and column_norms.min().item() > 0 and (
                    worst_residual <= rtol and cross_error <= quality["orthogonality_limit"]
                    and singleton_error <= quality["orthogonality_limit"])
                eligibility = dict(eligible=eligible, clusters=clusters,
                                   reason="Within-cluster orthogonality only" if eligible else
                                          "Cross-cluster, singleton, or individual eigenpair defect",
                                   cross_cluster_orthogonality=cross_error,
                                   singleton_norm_error=singleton_error,
                                   max_column_residual=worst_residual)
            quality["cluster_repair_eligibility"] = eligibility
        if not finite.item() or not math.isfinite(residual) or residual > rtol or orthogonality > quality["orthogonality_limit"]:
            raise InvalidEigenpairs(quality)
        return quality

    def normalized_input(self, s, dtype=None):
        # Power-of-two scaling preserves FP32 entries; solve -GG so ascending
        # ELPA eigenvalues select descending SOAP directions. FP64 here is only
        # the validation/norm accumulator, not an implicit FP64 eigensolve.
        squared = s.double().square().sum()
        dist.all_reduce(squared)
        norm = squared.sqrt().item()
        if not math.isfinite(norm):
            raise ValueError("Nonfinite Gram")
        exponent = -math.frexp(norm)[1] if norm else 0
        work = torch.empty_like(s, dtype=dtype or s.dtype)
        work.copy_(s)
        torch.ldexp(work, torch.tensor(exponent, device=s.device), out=work)
        work.neg_()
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
        values = -torch.ldexp(values, torch.tensor(-exponent, device=values.device))
        aq = self.product(s, q, n)
        raw = self.validate(s, q, values, n, f"raw ELPA{self.solver.algorithm}", aq=aq)
        # Neither input changes between raw validation and Rayleigh refinement.
        _, cols = indices(n, self.block, self.grid, self.rank)
        estimates = torch.zeros((2, n), dtype=self.dtype, device="cuda")
        estimates[0, list(cols)] = (q*aq).sum(0)
        estimates[1, list(cols)] = q.square().sum(0)
        dist.all_reduce(estimates)
        values = estimates[0]/estimates[1]
        # Stable exact Rayleigh keys are the approved policy, not approximate
        # cluster sorting. Raw pairs must pass BEFORE cluster canonicalization.
        order = torch.argsort(values, descending=True, stable=True)
        permute_columns_(q, n, order, self.block, self.grid)
        values = values[order]
        canonicalize(q, values, n, self.block, self.grid)
        final = self.validate(s, q, values, n, "canonicalized")
        return q, values, dict(raw=raw, final=final, exponent=exponent)

    def eigenbasis(self, s, n, native_timings=False, promote=False, retry=False):
        start = time.perf_counter()
        work, exponent = self.normalized_input(s, torch.float64 if promote else s.dtype)
        q, values, options = self.solver.solve(work, n, self.block, self.grid, self.comm, native_timings)
        del work
        input_exponent = exponent
        raw64 = repair = None
        if q.dtype == torch.float64:
            original_values = -torch.ldexp(values, torch.tensor(-exponent, device=values.device))
            native_rejection = None
            try:
                raw64 = self.validate(s.double(), q, original_values, n,
                                      "FP64 original quantized Gram", cluster_values=values)
            except InvalidEigenpairs as failure:
                if not failure.quality.get("cluster_repair_eligibility", {}).get("eligible", False):
                    raise
                native_rejection = failure.quality
            if native_rejection is not None:
                torch.cuda.synchronize()
                repair_start = time.perf_counter()
                cluster_reorth(q, values, n, self.block, self.grid)
                torch.cuda.synchronize()
                repair_s = time.perf_counter()-repair_start
                raw64 = self.validate(s.double(), q, original_values, n, "FP64 after cluster CGS2")
                repair = dict(attempts=1, native_rejection=native_rejection,
                              clusters=native_rejection["cluster_repair_eligibility"]["clusters"],
                              correction_s=repair_s)
            if promote:
                q, values = q.to(self.dtype), (-original_values).to(self.dtype)
                exponent = 0
        try:
            q, values, report = self.finish_basis(s, q, values, n, exponent)
        except InvalidEigenpairs as failure:
            if not retry or promote or s.dtype != torch.float32:
                raise
            rejected = failure.quality
        else:
            report.update(native_options=options, input_exponent=input_exponent, promoted=promote,
                          raw64=raw64, cluster_repair=repair,
                          validated_eigh_s=time.perf_counter()-start)
            return q, values, report
        # Leave the exception scope before allocating the retry: its traceback owns scratch.
        del q, values
        q, values, report = self.eigenbasis(s, n, promote=True)
        report.update(fp32_rejection=rejected, failed_fp32_native_s=options["native_call_s"],
                      validated_eigh_s=time.perf_counter()-start)
        return q, values, report

    def run(self, gradient, beta=.95):
        if self.state["ready"]:
            raise RuntimeError("Bootstrap is single-use; recurring SOAP is outside this component")
        start = time.perf_counter()
        self.form_grams(gradient, beta)
        outputs, diagnostics, values = [], [], []
        deliveries = []
        for s, n in zip(self.grams, self.shape):
            q, w, report = self.eigenbasis(s, n, retry=False)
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
    """Choose a deterministic projector-pivot basis INSIDE validated clusters."""
    rank = dist.get_rank()
    pr, pc = process_grid_shape
    row_numbers = block_cyclic_indices(size, block_size, rank // pc, pr)
    column_numbers = block_cyclic_indices(size, block_size, rank % pc, pc)
    rows = torch.tensor(row_numbers, dtype=torch.long, device=Q.device)
    columns = torch.tensor(column_numbers, dtype=torch.long, device=Q.device)
    # Ownership is static host metadata, not a GPU predicate to synchronize per pivot.
    local_rows = {row: i for i, row in enumerate(row_numbers)}
    values = eigenvalues.detach().cpu().tolist()
    radius = 8 * torch.finfo(eigenvalues.dtype).eps * max(map(abs, values))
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
                pivot = (diagonal >= maximum * (1 - size * torch.finfo(Q.dtype).eps)).nonzero()[0, 0].item()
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


def eigenvalue_clusters(values):
    spectrum = values.detach().cpu().tolist()
    if not all(a <= b for a, b in zip(spectrum, spectrum[1:])):
        raise ValueError("Ascending native eigenvalues required")
    # Same roundoff-scale cluster radius as the existing canonicalizer, in FP64.
    radius = 8*torch.finfo(torch.float64).eps*max(map(abs, spectrum))
    clusters = []
    start = 0
    while start < len(spectrum):
        end = start+1
        while end < len(spectrum) and abs(spectrum[end]-spectrum[start]) <= radius:
            end += 1
        if end-start > 1:
            clusters.append((start, end))
        start = end
    return clusters


@torch.no_grad()
def cluster_reorth(q, values, n, block, grid):
    """Two CGS passes only for validated within-cluster FP64 orthogonality defects."""
    if q.dtype != torch.float64 or not q.is_cuda or not 0 < block < n:
        raise ValueError("FP64 GPU shards and bounded panels required")
    clusters = eigenvalue_clusters(values)
    rows, cols = indices(n, block, grid, dist.get_rank())
    rr = torch.tensor(rows, device=q.device)
    vector = torch.empty(n, dtype=q.dtype, device=q.device)
    storage = torch.empty(n*block, dtype=q.dtype, device=q.device)
    for start, end in clusters:
        panels = []
        for first in range(start, end, block):
            owned = [i for i, c in enumerate(cols) if first <= c < min(end, first+block)]
            global_cols = [cols[i] for i in owned]
            panels.append((first, global_cols,
                           torch.tensor(owned, dtype=torch.long, device=q.device),
                           torch.tensor([c-first for c in global_cols], dtype=torch.long, device=q.device)))
        for column in range(start, end):
            vector.zero_()
            if column in cols:
                vector[rr] = q[:, cols.index(column)]
            dist.all_reduce(vector)
            for _ in range(2):
                for first, global_cols, owned, positions in panels:
                    if first >= column:
                        break
                    stop = min(column, first+block)
                    count = sum(c < stop for c in global_cols)
                    # Flat storage gives a contiguous n-by-width view even for a partial panel.
                    panel = storage[:n*(stop-first)].view(n, stop-first)
                    panel.zero_()
                    panel[rr[:, None], positions[None, :count]] = q[:, owned[:count]]
                    dist.all_reduce(panel)
                    vector -= panel @ (panel.T @ vector)
            norm = torch.linalg.vector_norm(vector)
            if not (torch.isfinite(norm) & (norm > 0)):
                raise RuntimeError("Cluster basis lost rank; no alternative repair")
            vector /= norm
            if column in cols:
                q[:, cols.index(column)] = vector[rr]
    return clusters
