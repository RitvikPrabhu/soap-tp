"""SOAP preconditioner: running Grams, initialization and QR refresh.

Bootstrap uses block-cyclic Grams for ELPA. Ordinary updates may retain
one Gram in native-row ownership. Refresh converts only as required.
"""
import ctypes as C
import hashlib
import os
import math
from bisect import bisect_left
from pathlib import Path

import torch
import torch.distributed as dist

from . import distributed as fp32
from .distributed import block_cyclic_indices, interval, indices, move


# --- TP and block-cyclic ownership ------------------------------------------


def allocate(n, block, grid, dtype):
    if not dist.is_initialized():
        raise RuntimeError('Initialize Torch WORLD before allocating Gram tiles')
    if len(grid) != 2 or min(grid) < 1 or math.prod(grid) != dist.get_world_size():
        raise ValueError('Process grid must match Torch WORLD')
    rows, cols = indices(n, block, grid, dist.get_rank())
    # ELPA owns column-major local tiles with a nonzero leading dimension.
    return torch.zeros((max(1, len(cols)), max(1, len(rows))), dtype=dtype, device='cuda').T


# --- FP32 scaling used before native ELPA -----------------------------------


def scale_power_two(x, exponent):
    """Scale FP32 by a power of two without premature subnormal rounding.

    ROCm ldexp can round normal power-of-two factors, so form exact
    float32 power-of-two factors from their exponent bits.
    """
    if x.dtype != torch.float32:
        raise ValueError("Expected FP32 input")

    bound, limit, shift = 126, 278, 23
    exponent = exponent.clamp(-limit, limit).to(torch.int32)
    large = exponent.clamp(-bound, bound)
    middle = (exponent - large).clamp(-bound, bound)
    small = exponent - large - middle

    # For downscaling, apply the smallest factor first.
    first = torch.where(exponent < 0, small, large)
    last = torch.where(exponent < 0, large, small)

    return (x * ((first + bound + 1) << shift).view(torch.float32)
            * ((middle + bound + 1) << shift).view(torch.float32)
            * ((last + bound + 1) << shift).view(torch.float32))


def distributed_norm_parts(x):
    """Distributed Frobenius norm as mantissa * 2**exponent, in FP32."""
    maximum = x.abs().amax()
    finite = torch.isfinite(maximum).to(torch.int32)
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)

    if not finite.item():
        raise ValueError("Nonfinite Gram input")

    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    _, exponent = torch.frexp(maximum)

    scaled = scale_power_two(x, -exponent)
    squared = scaled.square().sum()
    dist.all_reduce(squared)

    mantissa, adjustment = torch.frexp(squared.sqrt())
    return mantissa, exponent + adjustment


# --- Native ELPA1 / FP32 ----------------------------------------------------


class ELPA:
    """FP32 ELPA1 GPU eigensolver for block-cyclic Gram shards."""

    def __init__(self, library, solver=1, *, precision='fp32'):
        if precision != 'fp32' or solver != 1:
            raise ValueError("This bootstrap supports FP32 ELPA1 only")

        self.path = str(Path(library).resolve())
        self.lib = C.CDLL(self.path, mode=C.RTLD_GLOBAL)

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
            "elpa_eigenvectors_float": (None, [C.c_void_p] * 4 + [C.POINTER(C.c_int)]),
        }

        for name, (result, arguments) in signatures.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = result, arguments

        self.check(self.lib.elpa_init(20260202), "elpa_init")

    @staticmethod
    def check(status, name):
        if status:
            raise RuntimeError(f"{name}: ELPA status {status}")

    def solve(self, work, n, block, grid, comm, timings=False):
        """Run ELPA and return a BC eigenvector shard plus eigenvalues."""
        if work.dtype != torch.float32 or not work.is_cuda:
            raise ValueError("ELPA requires FP32 GPU input")

        nr, nc = work.shape
        valid_size = ((tuple(grid) == (1, 1) and (nr, nc) == (n, n))
                      if comm.size == 1 else nr * nc < n * n)
        if not nr or not nc or not valid_size or work.stride() != (1, nr):
            raise ValueError("ELPA requires a proper column-major BC shard")

        error = C.c_int()
        handle = self.lib.elpa_allocate(C.byref(error))
        self.check(error.value, "elpa_allocate")

        if not handle:
            raise RuntimeError("Null ELPA handle")

        options = dict(
            na=n, nev=n, local_nrows=nr, local_ncols=nc, nblk=block,
            mpi_comm_parent=comm.py2f(), process_row=comm.rank // grid[1],
            process_col=comm.rank % grid[1], timings=int(timings)
        )

        def set_option(key, value):
            self.lib.elpa_set_integer(handle, key.encode(), value, C.byref(error))
            self.check(error.value, key)

        try:
            for key, value in options.items():
                set_option(key, value)

            self.check(self.lib.elpa_setup(handle), "elpa_setup")

            gpu_options = {
                "solver": 1, "amd-gpu": 1, "use_gpu_id": 0,
                "gpu_tridiag": 1, "gpu_solve_tridi": 1, "gpu_trans_ev": 1,
            }

            for key, value in gpu_options.items():
                set_option(key, value)
                options[key] = value

            self.check(self.lib.elpa_setup_gpu(handle), "elpa_setup_gpu")

            # Confirm the native library actually accepted the required options.
            for key, expected in options.items():
                value = C.c_int()
                self.lib.elpa_get_integer(handle, key.encode(), C.byref(value), C.byref(error))
                self.check(error.value, "get " + key)
                if value.value != expected:
                    raise RuntimeError(f"ELPA option {key}: {value.value} != {expected}")

            q = torch.empty_like(work)
            values = torch.empty(n, dtype=torch.float32, device=work.device)

            # ctypes calls native GPU code outside the PyTorch stream scheduler.
            # Do not drop these fences until ELPA's actual stream contract is verified.
            torch.cuda.current_stream().synchronize()
            self.lib.elpa_eigenvectors_float(
                handle, work.data_ptr(), values.data_ptr(), q.data_ptr(), C.byref(error)
            )
            self.check(error.value, "elpa_eigenvectors_float")
            torch.cuda.synchronize()

            if timings and comm.rank == 0:
                self.lib.elpa_print_times(handle, b"elpa_solve_evp_real_1stage_single")

            return q, values, options

        finally:
            self.lib.elpa_deallocate(handle, C.byref(error))
            self.check(error.value, "elpa_deallocate")

    def close(self):
        error = C.c_int()
        self.lib.elpa_uninit(C.byref(error))
        self.check(error.value, "elpa_uninit")


# --- Per-parameter distributed Gram and eigenbasis manager -----------------


class TPBootstrap:
    """Runtime state for one FP32, row/column-sharded weight matrix.

    Persistent Grams use 2D block-cyclic layout; delivered Q bases use TP.
    `rotation` and `scalar_cache` are runtime resources, not optimizer moments.
    """

    def __init__(self, shape, shard_dim, library, comm, block=8, grid=None,
                 dtype=None, solver=1, *, groups=None, precision='fp32', streams=None,
                 rank_reduction=False, coupled_gram=False,
                 fuse_sketch_probes=False, wide_completion=False,
                 pipeline_recovery=False, overlap_gram_eigensolve=False,
                 optimize_validation=False, completion_width=512,
                 recovery_width=512):
        if precision != 'fp32' or dtype not in (None, torch.float32) or solver != 1:
            raise ValueError("TPBootstrap supports FP32 ELPA1 only")

        if comm.size not in (1, 2, 4, 8):
            raise ValueError("One, two, four or eight ranks required")

        if grid is None:
            grid = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4)}[comm.size]

        if math.prod(grid) != comm.size or shard_dim not in (0, 1):
            raise ValueError("Matching process grid and row/column TP required")

        if not 0 < block < min(shape):
            raise ValueError("Require properly bounded Gram tiles")

        for n in shape:
            if any(not r or not c for r, c in
                   (indices(n, block, grid, p) for p in range(comm.size))):
                raise ValueError("Every ELPA rank must own Gram rows and columns")

        self.shape, self.axis, self.block, self.grid = tuple(shape), shard_dim, block, grid
        self.rank, self.world, self.comm = comm.rank, comm.size, comm
        self.dtype = torch.float32
        self.solver = ELPA(library)
        self.rank_reduction = rank_reduction
        self.coupled_gram = coupled_gram
        # Bootstrap-only performance switches. All ranks must agree.
        self.fuse_sketch_probes = fuse_sketch_probes
        self.wide_completion = wide_completion
        self.pipeline_recovery = pipeline_recovery
        self.overlap_gram_eigensolve = overlap_gram_eigensolve
        self.optimize_validation = optimize_validation
        self.completion_width = completion_width
        self.recovery_width = recovery_width
        if (not isinstance(completion_width, int) or completion_width < 1
                or not isinstance(recovery_width, int) or recovery_width < 1):
            raise ValueError("Bootstrap panel widths must be positive integers")
        self._bc_index_cache = {}

        # All ranks participate in both Gram communication sequences.
        self.owns_groups = groups is None
        self.groups = ([dist.new_group(list(range(self.world))) for _ in range(2)]
                       if groups is None else groups)

        self.streams = streams if streams is not None else [torch.cuda.Stream() for _ in range(2)]
        self.delivery_stream = torch.cuda.Stream()

        # Gram matrices persist in BC storage; Q will be delivered in TP storage.
        self.grams = [allocate(n, block, grid, self.dtype) for n in shape]
        self.state = {"Q": None}
        self.rotation = None
        self.scalar_cache = {}
        self._gram_indices = {}
        self._gram_workspaces = {}
        self._delivery_plans = None
        self._gram_beta_configuration = None
        # Bootstrap always starts with BC Grams. Ordinary updates may retain
        # the sharded-side Gram in native logical row ownership instead.
        self.native_gram = False
        self._ordinary_groups = {}
        self._owns_ordinary_groups = True

    # Gram construction: native TP gradients -> block-cyclic L and R.
    def panel(self, g, start, end, group, out=None):
        """One native-sharded-axis panel; never the complete gradient."""
        length = self.shape[self.axis]
        panel = (torch.empty((end-start, self.shape[1-self.axis]), dtype=self.dtype, device=g.device)
                 if out is None else out)
        native = g if self.axis == 0 else g.T

        for p in range(self.world):
            lo, hi = interval(length, p, self.world)
            a, b = max(start, lo), min(end, hi)
            if a >= b:
                continue

            piece = panel[a-start:b-start]
            if self.rank == p:
                piece.copy_(native[a-lo:b-lo])
            dist.broadcast(piece, src=p, group=group)

        return panel

    def gram_tiles(self, g, side, beta, panel_consumer=None):
        """Complete one bounded column panel, delivered directly to its BC owners."""
        n, b, grid = self.shape[side], self.block, self.grid
        group, stream = self.groups[side], self.streams[side]
        target = self.grams[side]
        if side == self.axis and self.native_gram:
            # This Gram's contraction is already local. Retain complete rows
            # instead of packing and sending them to BC owners every step.
            with torch.cuda.stream(stream):
                logical = g if side == 0 else g.T
                complement = 1-beta
                storage = g.new_empty((b, self.shape[1-side]))
            for j in range(0, n, b):
                with torch.cuda.stream(stream):
                    width = min(b, n-j)
                    panel = self.panel(g, j, j+width, group, out=storage[:width])
                    if panel_consumer is not None:
                        panel_consumer(j, j+width, panel)
                    fp32.ema_(target[:, j:j+width], logical @ panel.T, beta, complement)
                yield
            return
        with torch.cuda.stream(stream):
            complement = 1-beta
            logical = g if side == 0 else g.T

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
                self._gram_indices[key] = row_index, send_rows, owned, receive_rows, {}

            row_index, send_rows, owned, receive_rows, splits = self._gram_indices[key]
            workspaces = self._gram_workspaces.setdefault(key, {})

        for j in range(0, n, b):
            with torch.cuda.stream(stream):
                width = min(b, n-j)
                owner_column = j//b % grid[1]
                local_column = j//b//grid[1]*b

                if side == self.axis:
                    # The contraction is local: route complete Gram rows
                    # to their block-cyclic owners, without summing again.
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
                    if panel_consumer is not None:
                        panel_consumer(j, j+width, panel)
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

                    if self.rank % grid[1] == owner_column:
                        offset = 0
                        for positions, size in zip(receive_rows, output_splits):
                            completed[positions] = receive[offset:offset+size].view(-1, width)
                            offset += size
                        tile = target[:, local_column:local_column+width]
                        fp32.ema_(tile, completed, beta, complement)
                    # Consumer kernels and the next use share this side's stream;
                    # request.wait() retains the collective-to-consumer dependency.
                    del partial

                else:
                    # The contraction is sharded: sum partial Gram rows
                    # into their block-cyclic owners.

                    if width not in workspaces:
                        workspaces[width] = [g.new_empty((rr.numel(), width)) for rr in row_index]
                    partial = logical @ logical[j:j+width].T

                    for process_row, rr in enumerate(row_index):
                        packet = workspaces[width][process_row]
                        torch.index_select(partial, 0, rr, out=packet)
                        owner = process_row*grid[1]+owner_column
                        request = dist.reduce(packet, dst=owner, group=group, async_op=True)
                        request.wait()
                        if self.rank == owner:
                            tile = target[:, local_column:local_column+width]
                            fp32.ema_(tile, packet, beta, complement)
                    del partial, packet

            yield

    def _start_grams(self, gradient, beta, first=0, defer=False, panel_consumer=None):
        """Enqueue both Gram updates; record a separate completion event per side."""
        lo, hi = interval(self.shape[self.axis], self.rank, self.world)
        expected = list(self.shape)
        expected[self.axis] = hi - lo

        if tuple(gradient.shape) != tuple(expected) or not gradient.is_cuda:
            raise ValueError(f"Expected native GPU TP shard {expected}")
        if gradient.dtype != torch.float32:
            raise ValueError("Expected FP32 gradient")

        configuration = (beta, gradient.device)
        mutable = isinstance(beta, torch.Tensor)

        if mutable or self._gram_beta_configuration != configuration:
            self._gram_beta = fp32.scalar(beta, gradient, beta=True)
            self._gram_beta_configuration = None if mutable else configuration

        beta = self._gram_beta

        # The caller produced G on its current stream. Wait before using G
        # on either of the two Gram-computation streams.
        ready = torch.cuda.Event()
        ready.record()
        for stream in self.streams:
            stream.wait_event(ready)

        # Launch every Gram collective in the same order on all ranks before
        # starting any eigensolver collective. No host threads or concurrent MPI.
        jobs = [(side, self.gram_tiles(gradient, side, beta, panel_consumer=panel_consumer)
                 if panel_consumer is not None and side == self.axis
                 else self.gram_tiles(gradient, side, beta)) for side in (first, 1-first)]
        events = [None, None]
        while jobs:
            pending = []
            for side, job in jobs:
                if next(job, False) is False:
                    if defer:
                        event = torch.cuda.Event()
                        event.record(self.streams[side])
                        events[side] = event
                else:
                    pending.append((side, job))
            jobs = pending
        if defer:
            return events
        # Preserve the original fences in ordinary SOAP and the native baseline.
        for stream in self.streams:
            stream.synchronize()
        return None

    def _finish_grams(self, events):
        """Join both producers and retain the existing collective finite check."""
        if events is not None:
            stream = torch.cuda.current_stream()
            for event in events:
                stream.wait_event(event)

        # Collective failure decision: do not let one rank enter ELPA alone.
        finite = (torch.isfinite(self.grams[0]).all()
                  & torch.isfinite(self.grams[1]).all()).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)

        if not finite.item():
            raise ValueError("Nonfinite Gram values")

        return self.grams

    def form_grams(self, gradient, beta=.95, *, panel_consumer=None):
        """Complete both Gram updates; optionally reuse the native-axis panels."""
        if panel_consumer is None:
            return self._finish_grams(self._start_grams(gradient, beta))
        return self._finish_grams(self._start_grams(gradient, beta, panel_consumer=panel_consumer))

    def normalized_input(self, s):
        """Prepare a scaled, negative BC Gram for ascending-order FP32 ELPA."""
        if s.dtype != torch.float32:
            raise ValueError("Expected FP32 Gram")
        _, norm_exponent = distributed_norm_parts(s)
        exponent = -norm_exponent.item()
        # Retain ELPA's exact column-major local layout.
        work = torch.empty_like(s)
        work.copy_(-scale_power_two(s, torch.tensor(exponent, device=s.device)))
        return work, exponent

    def _delivery_plan(self, n, axis, device):
        lo, hi = interval(n, self.rank, self.world)
        local = indices(n, self.block, self.grid, self.rank)
        cuts = [bisect_left(local[axis], n*p//self.world) for p in range(self.world+1)]
        sends = [(z-a)*len(local[1-axis]) for a, z in zip(cuts, cuts[1:])]
        receives, targets = [], []
        for src in range(self.world):
            owner = indices(n, self.block, self.grid, src)
            shard = owner[axis]
            part = shard[bisect_left(shard, lo):bisect_left(shard, hi)]
            size = len(part)*len(owner[1-axis])
            receives.append(size)
            if size:
                targets.append((torch.tensor(part, device=device)-lo,
                                torch.tensor(owner[1-axis], device=device)))
        return sends, receives, targets

    def _deliver_bc(self, x, n, axis):
        key = (n, axis)
        if key not in self._delivery_plans:
            self._delivery_plans[key] = self._delivery_plan(n, axis, x.device)
        sends, receives, targets = self._delivery_plans[key]
        # Sorted BC ownership already puts each destination's rows (or
        # columns) together. For column-major Q the send is just a view.
        send = (x if axis == 0 else x.T).contiguous().view(-1)
        recv = x.new_empty(sum(receives))
        dist.all_to_all_single(recv, send, receives, sends)
        width = recv.numel()//n
        out = x.new_empty((width, n) if axis == 0 else (n, width))
        logical = out if axis == 0 else out.T
        offset = 0
        for rows, cols in targets:
            size = len(rows)*len(cols)
            logical[rows[:, None], cols[None, :]] = recv[offset:offset+size].view(len(rows), len(cols))
            offset += size
        return out

    def deliver(self, q, n):
        """Pack each BC owner's TP intersections into one sharded exchange."""
        if self._delivery_plans is not None:
            return self._deliver_bc(q, n, 1)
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
        return output


    def native_eigh(self, gram, n):
        """Native FP32 ELPA; values are for -2**exponent * Gram, ascending."""
        work, exponent = self.normalized_input(gram)
        q, values, _ = self.solver.solve(work, n, self.block, self.grid, self.comm)
        return q, values, exponent

    def eigenbasis(self, gram, n):
        """Original independent eigenbasis interface."""
        return self.native_eigh(gram, n)[0]

    # Only the optional paths below use replicated *bounded* panels. The
    # gradient, original Grams and full eigenbases remain distributed.
    def _bc_indices(self, n, device):
        key = (n, device)
        if key not in self._bc_index_cache:
            rows, cols = indices(n, self.block, self.grid, self.rank)
            self._bc_index_cache[key] = (
                torch.tensor(rows, device=device, dtype=torch.long),
                torch.tensor(cols, device=device, dtype=torch.long))
        return self._bc_index_cache[key]

    def _column_slice(self, n, start, stop):
        # BC indices are sorted. Avoid CUDA boolean indexing and its dynamic
        # shape/host synchronization in the panel loops.
        _, cols = indices(n, self.block, self.grid, self.rank)
        return slice(bisect_left(cols, start), bisect_left(cols, stop))

    def _bc_partial(self, a, x, out, transpose=False):
        rows, cols = self._bc_indices(x.shape[0], x.device)
        out.zero_()
        if transpose:
            out[cols] = a.T @ x[rows]
        else:
            out[rows] = a @ x[cols]
        return out

    def _bc_product(self, a, x, transpose=False):
        """BC matrix times a replicated skinny panel; no dense Gram gather."""
        out = self._bc_partial(a, x, torch.empty_like(x, memory_format=torch.contiguous_format), transpose)
        dist.all_reduce(out)
        return out

    def _bc_columns(self, q, n, start, stop, out=None):
        rows, cols = self._bc_indices(n, q.device)
        take = self._column_slice(n, start, stop)
        panel = q.new_empty((n, stop-start)) if out is None else out
        panel.zero_()
        panel[rows[:, None], (cols[take]-start)[None, :]] = q[:, take]
        dist.all_reduce(panel)
        return panel

    def _accept(self, flag):
        """Every rank must take the same fallback branch."""
        flag = flag.to(dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    @staticmethod
    def _random(a, n, width, seed):
        rng = torch.Generator(device=a.device).manual_seed(seed)
        return torch.randn(n, width, generator=rng, dtype=a.dtype, device=a.device)

    def _shared_qr(self, x):
        """Factor a bounded skinny panel once; share its reflector convention."""
        k = x.shape[1]
        packet = x.new_empty(x.numel()+k)
        if self.rank == 0:
            try:
                factors, tau = torch.geqrf(x)
                packet[:x.numel()].copy_(factors.reshape(-1))
                packet[x.numel():].copy_(tau)
            except RuntimeError:
                packet.fill_(float('nan'))
        dist.broadcast(packet, src=0)
        if not torch.isfinite(packet).all().item():
            return None
        return packet[:x.numel()].view_as(x), packet[x.numel():]

    def _projected_eigh(self, b):
        """Small replicated FP32 problem; avoid tiny distributed ELPA setups."""
        k = b.shape[0]
        packet = b.new_empty(k*k+k)
        if self.rank == 0:
            try:
                values, v = torch.linalg.eigh((b+b.T)*.5)
                packet[:k*k].copy_(v.reshape(-1))
                packet[k*k:].copy_(values)
            except RuntimeError:
                packet.fill_(float('nan'))
        dist.broadcast(packet, src=0)
        v, values = packet[:k*k].view(k, k), packet[k*k:]
        if not torch.isfinite(packet).all().item():
            return None
        norm = b.norm().clamp_min(torch.finfo(b.dtype).tiny)
        error = (b @ v - v*values).norm()/norm
        orth = (v.T @ v - torch.eye(k, device=b.device, dtype=b.dtype)).norm()
        if not self._accept((error <= 2e-4) & (orth <= 2e-6+2e-4*math.sqrt(k))):
            return None
        return values, v

    def _complete(self, gram, n, u, factors, tau):
        """Generate full BC eigenbasis in independently tuned column panels."""
        k = u.shape[1]
        rows, cols = self._bc_indices(n, gram.device)
        out = torch.empty_like(gram)
        active = self._column_slice(n, 0, k).stop
        out[:, :active] = u[rows[:, None], cols[:active][None, :]]
        # Bound workspace even for a one-process-column grid. The ELPA tile
        # width is not a good proxy for the ORMQR kernel's preferred width.
        width = min(self.completion_width if self.wide_completion else self.block,
                    max(1, n//2))
        for start in range(active, cols.numel(), width):
            stop = min(start+width, cols.numel())
            eye = gram.new_zeros((n, stop-start))
            eye[cols[start:stop], torch.arange(stop-start, device=gram.device)] = 1
            out[:, start:stop] = torch.ormqr(
                factors, tau, eye, left=True, transpose=False)[rows]
        return out

    def _range_ok(self, a, q, seed, probes=None):
        if probes is None:
            probes = self._bc_product(a, self._random(a, q.shape[0], 8, seed))
        error = (probes-q @ (q.T @ probes)).norm()
        norm = probes.norm().clamp_min(torch.finfo(a.dtype).tiny)
        return self._accept(error/norm <= 1e-5)

    def reduced_eigh(self, gram, n, rank_ceiling):
        """Sketch, QR, projected eigensolve, full completion; otherwise native."""
        # This conservative crossover is a heuristic, not a measured threshold.
        width = rank_ceiling+16
        if width > n//2:
            return None
        a, exponent = self.normalized_input(gram)
        probes = None
        for k in (width, width+16):
            if k > n//2:
                break
            omega = self._random(a, n, k, 12345)
            if self.fuse_sketch_probes and probes is None:
                # Independent seeds; combine only the applications of A.
                psi = self._random(a, n, 8, 54321)
                sampled = self._bc_product(a, torch.cat((omega, psi), dim=1))
                y, probes = sampled[:, :k].contiguous(), sampled[:, k:].contiguous()
                del psi, sampled
            else:
                # Unfused: probes are applied separately after QR.
                # Fused expansion: reuse the original independent probes.
                y = self._bc_product(a, omega)
            del omega
            qr = self._shared_qr(y)
            if qr is None:
                break
            factors, tau = qr
            q = torch.linalg.householder_product(factors, tau)
            if not self._range_ok(a, q, 54321, probes=probes):
                continue
            projected = q.T @ self._bc_product(a, q)
            solved = self._projected_eigh(projected)
            if solved is None:
                break
            values, v = solved
            basis = self._complete(gram, n, q @ v, factors, tau)
            if not self._accept(torch.isfinite(basis).all()):
                break
            # Ascending eigenvalues of the negative Gram; the omitted space
            # is treated as null. Tiny positive values of the negative Gram
            # are numerical tails, not usable singular values.
            return basis, torch.cat((values.clamp_max(0), values.new_zeros(n-k))), exponent
        return None

    def solve_gram(self, gram, n, rank_ceiling):
        if self.rank_reduction and rank_ceiling+16 <= n//2:
            reduced = self.reduced_eigh(gram, n, rank_ceiling)
            if reduced is not None:
                return reduced
        return self.native_eigh(gram, n)

    def _gradient_partial(self, f, v, large_side, out):
        """Local contribution to F @ V, with the original TP ownership."""
        if self.axis == large_side:
            lo, hi = interval(self.shape[large_side], self.rank, self.world)
            out.zero_()
            torch.mm(f, v, out=out[lo:hi])
        else:
            lo, hi = interval(v.shape[0], self.rank, self.world)
            torch.mm(f, v[lo:hi], out=out)
        return out

    def _gradient_product(self, f, v, large_side):
        out = f.new_empty((self.shape[large_side], v.shape[1]))
        self._gradient_partial(f, v, large_side, out)
        dist.all_reduce(out)
        return out

    def _recovery_panel_width(self, d, k):
        if self.pipeline_recovery:
            return min(self.recovery_width, max(1, (d-1)//2), k)
        return min(self.block, max(1, d//2), k)

    def _recover_panels(self, f, small_q, small_side, lam, k, u, out):
        """Two-buffer pipeline: fetch V on the communication stream, GEMM on
        the caller stream, reduce on the communication stream, then store.

        All ranks issue the same ordered WORLD collectives on one stream.
        Events protect the buffer producer, consumer and next reuse. The
        last (short) panel uses a contiguous view of the same flat buffer.
        """
        large_side = 1-small_side
        d, n = self.shape[small_side], self.shape[large_side]
        rows, cols = self._bc_indices(n, f.device)
        # Two fetch buffers must not collectively replicate the full small
        # basis. For very small/single-panel problems, use the serial path.
        width = self._recovery_panel_width(d, k)
        # Keep the unfused arithmetic when the pipeline switch is off.
        inv = lam[:k].rsqrt() if self.pipeline_recovery else None

        def store(panel, start, stop):
            if inv is None:
                panel.div_(lam[start:stop].sqrt())
            else:
                panel.mul_(inv[start:stop])
            if u is not None:
                u[:, start:stop].copy_(panel)
            else:
                take = self._column_slice(n, start, stop)
                out[:, take] = panel[rows[:, None], (cols[take]-start)[None, :]]

        if not self.pipeline_recovery or not f.is_cuda or 2*width >= d or width >= k:
            # Also used for mathematical CPU tests, not a CPU training backend.
            for start in range(0, k, width):
                stop = min(k, start+width)
                v = self._bc_columns(small_q, d, start, stop)
                store(self._gradient_product(f, v, large_side), start, stop)
            return

        compute = torch.cuda.current_stream(f.device)
        comm = self.delivery_stream
        vbuf = [f.new_empty(d*width) for _ in range(2)]
        pbuf = [f.new_empty(n*width) for _ in range(2)]
        # Initialize both cached BC index tensors on the producer stream.
        # Otherwise the first fetch may populate the cache on the comm stream.
        small_rows, small_cols = self._bc_indices(d, f.device)
        ready = torch.cuda.Event()
        ready.record(compute)
        comm.wait_event(ready)
        for buffer in vbuf+pbuf:
            buffer.record_stream(comm)
        # small_q was produced on the caller stream. Its storage must stay
        # alive through communication even if the caller releases it early.
        small_q.record_stream(comm)
        for tensor in (small_rows, small_cols):
            tensor.record_stream(comm)
        free = [None, None]

        def fetch(start):
            stop = min(k, start+width)
            slot = (start//width) % 2
            count = stop-start
            v = vbuf[slot][:d*count].view(d, count)
            p = pbuf[slot][:n*count].view(n, count)
            with torch.cuda.stream(comm):
                if free[slot] is not None:
                    comm.wait_event(free[slot])
                self._bc_columns(small_q, d, start, stop, out=v)
                fetched = torch.cuda.Event()
                fetched.record(comm)
            return start, stop, slot, v, p, fetched

        current = fetch(0)
        while current is not None:
            start, stop, slot, v, p, fetched = current
            compute.wait_event(fetched)
            self._gradient_partial(f, v, large_side, p)
            produced = torch.cuda.Event()
            produced.record(compute)

            # Enqueue the next fetch before waiting for this panel's GEMM.
            # RCCL may now transfer V[i+1] while the GPU computes F @ V[i].
            following = fetch(stop) if stop < k else None
            with torch.cuda.stream(comm):
                comm.wait_event(produced)
                request = dist.all_reduce(p, async_op=True)
                request.wait()
                reduced = torch.cuda.Event()
                reduced.record(comm)
            compute.wait_event(reduced)
            store(p, start, stop)
            free[slot] = torch.cuda.Event()
            free[slot].record(compute)
            current = following

    def _recovered_orth_ok(self, u, n, width):
        """Exact orthogonality check, in bounded BLAS-3 panels."""
        orth2 = u.new_zeros(())
        k = u.shape[1]
        for start in range(0, k, width):
            stop = min(k, start+width)
            inner = u.T @ u[:, start:stop]
            inner[start:stop].diagonal().sub_(1)
            orth2 += inner.square().sum()
        return self._accept(orth2.sqrt() <= (2e-6+2e-4*math.sqrt(n))*.5)

    def _coupled_valid(self, a, u, out, lam, k, n, width):
        """Keep every recovered-column residual; fuse full-rank products.

        With optimize_validation, reject bad skinny panels early and pack
        full-rank orthogonality and residual reductions together. Otherwise
        evaluate both original checks. No weakened tolerances.
        """
        limit = (2e-6+2e-4*math.sqrt(n))*.5
        norm2 = a.square().sum()
        dist.all_reduce(norm2)
        norm = norm2.sqrt().clamp_min(torch.finfo(a.dtype).tiny)
        orth2 = a.new_zeros(())
        worst = a.new_zeros(())
        for start in range(0, k, width):
            stop = min(k, start+width)
            if u is not None:
                panel = u[:, start:stop].contiguous()
                # The optimized path already checked the entire U.T @ U.
                inner = None if self.optimize_validation else u.T @ panel
                residual = self._bc_product(a, panel)
            else:
                panel = self._bc_columns(out, n, start, stop)
                if self.optimize_validation:
                    # Same replicated shape and SUM reduction; pack both.
                    packed = a.new_empty((2, n, stop-start))
                    self._bc_partial(out, panel, packed[0], transpose=True)
                    self._bc_partial(a, panel, packed[1])
                    dist.all_reduce(packed)
                    inner, residual = packed[0], packed[1]
                else:
                    inner = self._bc_product(out, panel, transpose=True)
                    residual = self._bc_product(a, panel)
            if inner is not None:
                inner[start:stop].diagonal().sub_(1)
                orth2 += inner.square().sum()
            residual.sub_(panel*lam[start:stop])
            worst = torch.maximum(worst, (torch.linalg.vector_norm(residual, dim=0)/norm).amax())
        return self._accept((orth2.sqrt() <= limit) & (worst <= 2e-4))

    def coupled_eigh(self, gradient, small_side, small_q, values, exponent, before_validate=None):
        """Try direct coupled recovery, without rotating the recovered vectors.

        Reject weak/unstable recovery; never apply a second projected solve.
        The smaller basis is reused if this path fails.
        """
        large_side = 1-small_side
        d, n = self.shape[small_side], self.shape[large_side]
        gram = self.grams[large_side]
        # Native ELPA returns replicated eigenvalues. Agree on one copy for
        # threshold selection, including for clustered eigenvalues.
        dist.broadcast(values, src=0)
        lam = -values
        k = int((lam > lam.max()*1e-5).sum().item())
        if k == 0 or (k != n and k > n//2):
            return None  # avoid a near-square replicated completion panel
        # Scale F so that F.T @ F matches the smaller solver's positive
        # normalized Gram: 2**exponent * (1-beta) * G.T @ G (or G @ G.T).
        half = torch.tensor(exponent//2, device=gradient.device)
        f = scale_power_two(gradient, half)
        f.mul_(((1-self._gram_beta)*(2**(exponent % 2))).sqrt())
        if large_side == 1:
            f = f.T
        out = torch.empty_like(gram) if k == n else None
        u = gram.new_empty((n, k)) if k < n else None
        self._recover_panels(f, small_q, small_side, lam, k, u, out)
        del f

        width = self._recovery_panel_width(d, k)
        # Many FP32 direct-recovery failures are orthogonality failures. This
        # check does not need the large Gram; skip all Gram residual products
        # when the recovered skinny panel is already invalid.
        if (self.optimize_validation and u is not None
                and not self._recovered_orth_ok(u, n, width)):
            return None
        # Recovery only needs G and the small eigensystem; wait for the large
        # Gram at its first use (not before the recovery GEMMs).
        if before_validate is not None:
            before_validate()
        a = scale_power_two(gram, torch.tensor(exponent, device=gram.device))
        if not self._coupled_valid(a, u, out, lam, k, n, width):
            return None
        if u is not None:
            qr = self._shared_qr(u)
            if qr is None:
                return None
            factors, tau = qr
            q = torch.linalg.householder_product(factors, tau)
            # Check discarded directions before treating them as null.
            if not self._range_ok(a, q, 67891):
                return None
            out = self._complete(gram, n, u, factors, tau)
        if not self._accept(torch.isfinite(out).all()):
            return None
        return out

    @torch.no_grad()
    def run(self, gradient, beta=.95, rank_ceiling=None):
        """First gradient: form persistent BC Grams and deliver both TP bases."""
        if self.state['Q'] is not None:
            raise RuntimeError('Bootstrap is single-use')
        ceiling = min(self.shape)
        if rank_ceiling is not None:
            if not isinstance(rank_ceiling, int) or rank_ceiling < 0:
                raise ValueError('Expected a nonnegative initial-gradient rank ceiling')
            ceiling = min(ceiling, rank_ceiling)
        small = 1 if self.shape[1] <= self.shape[0] else 0
        large = 1-small
        overlap = self.overlap_gram_eigensolve
        events = self._start_grams(gradient, beta, first=small, defer=True) if overlap else None
        pending = events is not None
        if not pending:
            self.form_grams(gradient, beta)

        def finish_grams():
            nonlocal pending
            if pending:
                self._finish_grams(events)
                pending = False

        def solve(side):
            if pending:
                torch.cuda.current_stream().wait_event(events[side])
            # All Gram collectives were enqueued in the same order on all
            # ranks. Allow the small solve to begin after its producer event.
            # ELPA's native GPU fences remain intact: actual overlap depends
            # on the HIP/MPI/ELPA build and must be qualified on Frontier.
            return self.solve_gram(self.grams[side], self.shape[side], ceiling)

        outputs, deliveries = [None, None], []

        def deliver(side, q):
            ready = torch.cuda.Event()
            ready.record()
            self.delivery_stream.wait_event(ready)
            with torch.cuda.stream(self.delivery_stream):
                outputs[side] = self.deliver(q, self.shape[side])
                end = torch.cuda.Event()
                end.record()
                q.record_stream(self.delivery_stream)
            deliveries.append(end)

        try:
            if self.coupled_gram:
                q, values, exponent = solve(small)
                other = self.coupled_eigh(gradient, small, q, values, exponent,
                                          before_validate=finish_grams)
                # A skipped/rejected recovery may not have reached validation.
                finish_grams()
                deliver(small, q)
                del q, values
                if other is None:
                    other, _, _ = solve(large)
                deliver(large, other)
                del other
            else:
                # Preserve the original baseline ordering when flags are off.
                for side in ((small, large) if overlap else (0, 1)):
                    q, _, _ = solve(side)
                    deliver(side, q)
                    del q
                finish_grams()
        finally:
            # Keep producer/consumer lifetimes safe on an exceptional exit.
            # Do not initiate a new collective from exception cleanup.
            if pending:
                for event in events:
                    event.synchronize()
            for end in deliveries:
                end.synchronize()
        self.state['Q'] = outputs
        return self.state

    def close(self):
        if self._owns_ordinary_groups:
            for groups in self._ordinary_groups.values():
                groups.close()
        if self.owns_groups:
            for group in self.groups:
                dist.destroy_process_group(group)
        self.solver.close()


# --- Native blocked Householder QR ------------------------------------

panel_library = None
panel_identity = None
if os.environ.get('SOAP_BLOCKED_PANEL_LIBRARY'):
    path = Path(os.environ['SOAP_BLOCKED_PANEL_LIBRARY']).resolve(strict=True)
    panel_library = C.CDLL(str(path), mode=C.RTLD_LOCAL)
    panel_library.soap_blocked_panel_qr.argtypes = [C.c_void_p]*2+[C.c_int]*3+[C.c_void_p]
    panel_library.soap_blocked_panel_qr.restype = C.c_int
    panel_library.soap_blocked_panel_qr_calls.argtypes = []
    panel_library.soap_blocked_panel_qr_calls.restype = C.c_ulonglong
    panel_library.soap_blocked_compact_t.argtypes = [C.c_void_p]*3+[C.c_int, C.c_void_p]
    panel_library.soap_blocked_compact_t.restype = C.c_int
    panel_library.soap_blocked_compact_t_calls.argtypes = []
    panel_library.soap_blocked_compact_t_calls.restype = C.c_ulonglong
    panel_identity = dict(backend='scaled_fp32_explicit_hip', path=str(path),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@torch.no_grad()
def factor_panel(panel, packed=None, tau=None):
    if panel.dtype != torch.float32:
        raise ValueError('Panel QR requires FP32')
    if panel.device.type == 'cpu':
        return torch.geqrf(panel.contiguous())  # Explicit CPU development path only.
    if panel_library is None:
        raise RuntimeError('SOAP_BLOCKED_PANEL_LIBRARY is required for GPU blocked QR')
    m, width = panel.shape
    if packed is None:
        packed = torch.empty((width, m), device=panel.device, dtype=panel.dtype).T
    if (packed.shape != panel.shape or packed.dtype != panel.dtype or packed.device != panel.device
            or packed.stride() != (1, m)):
        raise ValueError('Panel QR requires matching owned column-major storage')
    packed.copy_(panel)
    if tau is None:
        tau = panel.new_empty(width)
    if tau.shape != (width,) or tau.dtype != panel.dtype or tau.device != panel.device or tau.stride() != (1,):
        raise ValueError('Panel QR requires matching contiguous tau storage')
    status = panel_library.soap_blocked_panel_qr(packed.data_ptr(), tau.data_ptr(),
             m, width, m, torch.cuda.current_stream(panel.device).cuda_stream)
    if status:
        raise RuntimeError(('Blocked FP32 panel launch failed', status))
    return packed, tau


@torch.no_grad()
def householder(a, q, n, rows, cols, block=32, *, q_rows=None, overlap_q=False, axis=None):
    if a.dtype != torch.float32 or q.dtype != torch.float32:
        raise ValueError('Blocked TP QR requires FP32')
    if n < 2 or block < 1 or a.shape != (len(rows), len(cols)):
        raise ValueError('Invalid blocked TP QR dimensions')
    row_tp, col_tp = len(cols) == n, len(rows) == n
    if row_tp and col_tp and dist.get_world_size() == 1 and axis in (0, 1):
        row_tp, col_tp = axis == 0, axis == 1
    if q_rows is None:
        if a.shape != q.shape:
            raise ValueError('Invalid blocked TP QR dimensions')
    elif not col_tp or q.shape != (len(q_rows), n):
        raise ValueError('Row-built Q requires column-sharded input and owned Q rows')
    if row_tp == col_tp:
        raise ValueError('Blocked QR requires native ROW or COL TP shards')
    if a.is_cuda and panel_library is None:
        raise RuntimeError('Explicit GPU panel library missing before QR')
    panel_calls = panel_library.soap_blocked_panel_qr_calls() if a.is_cuda else 0
    t_calls = panel_library.soap_blocked_compact_t_calls() if a.is_cuda else 0
    rr = torch.tensor(rows, device=a.device, dtype=torch.long)
    cc = torch.tensor(cols, device=a.device, dtype=torch.long)
    # The input and R keep their original ownership. Q may own rows instead.
    if q_rows is None:
        q.copy_((rr[:, None] == cc[None, :]).to(a.dtype))
    else:
        qr = torch.tensor(q_rows, device=q.device, dtype=torch.long)
        q.copy_((qr[:, None] == rr[None, :]).to(a.dtype))
    # Even small cases never replicate a full n-by-n input or basis.
    block = min(block, max(1, n//2))
    panel_storage = a.new_empty(n*block)
    packed_storage = a.new_empty(n*block) if a.is_cuda else None
    tau_storage = a.new_empty(block) if a.is_cuda else None
    rlo, rhi = (rows[0], rows[-1]+1) if rows else (0, 0)
    clo, chi = (cols[0], cols[-1]+1) if cols else (0, 0)
    stats = dict(backend='blocked_tp', panels=(n+block-1)//block, block=block,
                 panel_backend=panel_identity if a.is_cuda else dict(backend='cpu_torch_geqrf_development'))
    if q_rows is not None:
        stats['q_layout'] = 'row'
    overlap = overlap_q and col_tp and q_rows is None
    if overlap:
        stats['overlap_q'] = True
    for start in range(0, n, block):
        stop = min(n, start+block)
        width = stop-start
        local_active = min(max(start-rlo, 0), len(rows))
        panel_lo, panel_hi = max(clo, start), min(chi, stop)
        panel = panel_storage[:(n-start)*width].view(n-start, width)
        panel.zero_()  # Unowned entries must remain zero for the panel reduction.
        if row_tp:
            panel[max(rlo-start, 0):max(rhi-start, 0)] = a[local_active:, start:stop]
        elif panel_lo < panel_hi:
            panel[:, panel_lo-start:panel_hi-start] = a[start:, panel_lo-clo:panel_hi-clo]
        dist.all_reduce(panel)
        # Every rank factors the identical bounded panel; no scalar MPI/RCCL loop.
        packed = packed_storage[:panel.numel()].view(width, n-start).T if a.is_cuda else None
        tau = tau_storage[:width] if a.is_cuda else None
        packed, tau = factor_panel(panel, packed, tau)
        # The collected panel is dead after packing; reuse its row-major storage for V.
        v = torch.tril(packed, diagonal=-1, out=panel)
        diagonal = torch.arange(width, device=a.device)
        v[diagonal, diagonal] = 1
        # H0 ... Hb-1 = I - V T V.T, including tau=0 identity reflectors.
        inner = v.T @ v
        if a.is_cuda:
            if (width > 64 or inner.shape != (width, width) or tau.shape != (width,) or
                    inner.stride() != (width, 1) or tau.stride() != (1,) or tau.dtype != torch.float32):
                raise ValueError('Native compact T requires contiguous FP32 factors and width <= 64')
            t = a.new_empty((width, width))
            status = panel_library.soap_blocked_compact_t(inner.data_ptr(), tau.data_ptr(), t.data_ptr(),
                     width, torch.cuda.current_stream(a.device).cuda_stream)
            if status:
                raise RuntimeError(('Blocked FP32 compact T launch failed', status))
        else:
            t = a.new_zeros((width, width))
            for j in range(width):
                t[j, j] = tau[j]
                if j:
                    t[:j, j] = -tau[j]*(t[:j, :j] @ inner[:j, j])
        # The Q product is independent of the trailing power/R updates.
        # Row-built Q needs no reduction and retains its existing path.
        if row_tp or q_rows is not None:
            q_active, vc = q[:, start:], v
        else:
            local_col = min(max(start-clo, 0), len(cols))
            q_active = q[:, local_col:]
            vc = v[max(clo-start, 0):max(chi-start, 0)]
        if overlap:
            q_dots = q_active @ vc
            pending = dist.all_reduce(q_dots, async_op=True)

        first = min(max(stop-clo, 0), len(cols))
        vr = v[max(rlo-start, 0):max(rhi-start, 0)] if row_tp else v
        if (row_tp and stop < n) or (col_tp and first < len(cols)):
            trailing = a[local_active:, stop:] if row_tp else a[start:, first:]
            dots = vr.T @ trailing
            if row_tp:
                dist.all_reduce(dots)
            trailing.addmm_(vr, t.T @ dots, beta=1, alpha=-1)
        # Store R in the original native panel; finished rows stay unchanged.
        # V has already copied the reflectors, so packed's lower triangle is dead.
        rpanel = packed.triu_()
        if row_tp:
            a[local_active:, start:stop] = rpanel[max(rlo-start, 0):max(rhi-start, 0)]
        elif panel_lo < panel_hi:
            a[start:, panel_lo-clo:panel_hi-clo] = rpanel[:, panel_lo-start:panel_hi-start]
        if overlap:
            # Join before using the reduced product or reusing panel storage.
            pending.wait()
        else:
            q_dots = q_active @ vc
            if col_tp and q_rows is None:
                dist.all_reduce(q_dots)
        q_active.addmm_(q_dots @ t, vc.T, beta=1, alpha=-1)
    if a.is_cuda:
        stats['panel_calls'] = panel_library.soap_blocked_panel_qr_calls()-panel_calls
        stats['compact_t_calls'] = panel_library.soap_blocked_compact_t_calls()-t_calls
        if stats['panel_calls'] != stats['panels'] or stats['compact_t_calls'] != stats['panels']:
            raise RuntimeError('Blocked panel/T dispatch count mismatch')
    return stats


# --- Basis refresh and variance permutation ---------------------------

def _tuned_blocks(shape, world, grid):
    return (world == 8 and (grid is None or tuple(grid) == (2, 4))
            and len(shape) == 2)


def tp_indices(b, n, axis=None):
    axis = b.axis if axis is None else axis
    lo, hi = interval(n, b.rank, b.world)
    return (list(range(lo, hi)), list(range(n))) if axis == 0 else (
        list(range(n)), list(range(lo, hi)))


@torch.no_grad()
def owner_product(b, a, q, n, axis=None):
    """Multiply a block-cyclic Gram by a row- or column-sharded basis."""
    axis = b.axis if axis is None else axis
    rows, cols = tp_indices(b, n, axis)
    ar, ac = indices(n, b.block, b.grid, b.rank)

    if not hasattr(b, '_product_indices'):
        b._product_indices = {}

    key = (n, q.device, axis)
    if key not in b._product_indices:
        b._product_indices[key] = [torch.tensor(x, device=q.device, dtype=torch.long) for x in (rows, ar, ac)]

    rr, ari, aci = b._product_indices[key]

    out = torch.empty_like(q)
    ranges = [(owner, *interval(n, owner, b.world)) for owner in range(b.world)] if axis == 1 else [(None, 0, n)]
    width_limit = min(b.block, max(1, n//2))

    for owner, lo, hi in ranges:
        for start in range(lo, hi, width_limit):
            stop = min(hi, start+width_limit)
            width = stop-start
            panel = q.new_zeros((n, width))

            if axis == 0:
                panel[rr] = q[:, start:stop]
                dist.all_reduce(panel)
            else:
                if b.rank == owner:
                    panel.copy_(q[:, start-lo:stop-lo])
                dist.broadcast(panel, src=owner)

            partial = torch.zeros_like(panel)
            partial[ari] = a @ panel[aci]

            if axis == 1:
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


def _direct_permutation(b, value, order, side):
    # Equal shards: invert the destination-to-source permutation and group
    # each rank's requested coordinates by final owner, in output order.
    n, p = order.numel(), b.world
    d = n // p
    lo = b.rank*d
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(n, device=order.device))
    positions, send_idx = inverse[lo:lo+d].sort()
    owners, restore = (order[lo:lo+d] // d).sort(stable=True)
    cuts = torch.arange(p+1, device=order.device)
    send_cuts = torch.searchsorted(positions, cuts*d)
    recv_cuts = torch.searchsorted(owners, cuts)

    send = value.movedim(side, 0).index_select(0, send_idx).contiguous()
    recv = torch.empty_like(send)
    # Convert coordinate counts to element counts for a single flat exchange.
    tx, rx = (torch.stack((send_cuts, recv_cuts)).diff(dim=1)
              * value.shape[1-side]).tolist()
    dist.all_to_all_single(recv.view(-1), send.view(-1), rx, tx)
    result = torch.empty_like(value)
    result.movedim(side, 0).index_copy_(0, restore, recv)
    return result


def permute_state(b, value, order, side, axis=None):
    """Stable-key coordinate permutation; ownership is unchanged."""
    axis = b.axis if axis is None else axis
    if side != axis:
        return value.index_select(side, order)

    n = order.numel()
    if getattr(b, 'direct_permutation', False) and n and n % b.world == 0:
        return _direct_permutation(b, value, order, side)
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
    layouts = getattr(b, 'basis_layouts', (b.axis, b.axis))
    for side, (n, gram, q) in enumerate(zip(b.shape, b.grams, b.state['Q'])):
        layout = layouts[side]
        axis = b.axis if layout == 2 else layout
        q = move(b, q, (n, n), layout, axis)
        rows, cols = tp_indices(b, n, axis)
        if getattr(b, 'native_gram', False) and side == b.axis:
            gram = move(b, gram, (n, n), 0, 3)
        power = owner_product(b, gram, q, n, axis) if axis != b.axis else owner_product(b, gram, q, n)
        del gram

        estimate = q.new_zeros(n)
        estimate[torch.tensor(cols, device=q.device, dtype=torch.long)] = (q*power).sum(0)
        dist.all_reduce(estimate)

        order = torch.argsort(estimate, descending=True, stable=True)
        power = (permute_state(b, power, order, 1, axis) if axis != b.axis
                 else permute_state(b, power, order, 1))

        work = power  # QR may overwrite the now-dead power product.
        row_built = layout == 1 and getattr(b, 'row_built_q', False)
        q_rows = tp_indices(b, n, 0)[0] if row_built else None
        new = q.new_empty((len(q_rows), n)) if row_built else torch.empty_like(q)

        torch.cuda.synchronize()
        width = 64 if _tuned_blocks(b.shape, b.world, b.grid) else 32
        stats = (householder(work, new, n, rows, cols, width, q_rows=q_rows, axis=axis)
                 if row_built else householder(work, new, n, rows, cols, width,
                                                overlap_q=getattr(b, 'overlap_q', False), axis=axis))
        if stats['backend'] != 'blocked_tp':
            raise RuntimeError('Blocked TP QR dispatch mismatch')

        torch.cuda.synchronize()

        # Deliver Q once from the construction layout to the original owners.
        bases.append(move(b, new, (n, n), 0 if row_built else axis, layout))
        orders.append(order)
        last.append(dict(order=None, estimate=None, diagnostic_capture='disabled',
                         residual=None, orthogonality=None, validation='disabled',
                         backend='blocked_tp', sort_policy='stable_exact_keys_v1', qr_dispatch=stats))

    for side, order in enumerate(orders):
        variance = permute_state(b, variance, order, side)

    b.state['Q'] = bases
    b.last_refresh = last

    return variance


def refresh_rotation(b, state):
    # The QR backend supports either native 1D orientation; only 2D moment
    # tiles need to cross the layout boundary for the variance permutation.
    state['V'] = refresh_qr(b, fp32.native_moment(b, state['V']))
    b.rotation.update_bases(*b.state['Q'])
    state['V'] = move(b, state['V'], b.shape, b.axis,
                               getattr(b, 'moment_layout', b.axis))

