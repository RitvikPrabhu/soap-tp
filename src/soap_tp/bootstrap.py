"""FP32 bootstrap for tensor-parallel SOAP.

TP gradient -> block-cyclic Grams -> ELPA eigenvectors -> TP eigenbases.
The Grams stay block-cyclic for later QR refreshes.
"""
import ctypes as C
import math
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

from . import fp32


# --- TP and block-cyclic ownership ------------------------------------------


@lru_cache(maxsize=None)
def block_cyclic_indices(n, block, process, count):
    """Ascending global indices owned by one row/column of the process grid."""
    if n < 0 or block < 1 or count < 1 or not 0 <= process < count:
        raise ValueError('Require nonnegative size, positive block/count and a valid process')
    return tuple(i for start in range(process*block, n, count*block)
                 for i in range(start, min(start+block, n)))


def interval(n, rank, world):
    return n * rank // world, n * (rank + 1) // world


def allocate(n, block, grid, dtype):
    if not dist.is_initialized():
        raise RuntimeError('Initialize Torch WORLD before allocating Gram tiles')
    if len(grid) != 2 or min(grid) < 1 or math.prod(grid) != dist.get_world_size():
        raise ValueError('Process grid must match Torch WORLD')
    rows, cols = indices(n, block, grid, dist.get_rank())
    # ELPA owns column-major local tiles with a nonzero leading dimension.
    return torch.zeros((max(1, len(cols)), max(1, len(rows))), dtype=dtype, device='cuda').T


def indices(n, block, grid, rank):
    return (block_cyclic_indices(n, block, rank // grid[1], grid[0]),
            block_cyclic_indices(n, block, rank % grid[1], grid[1]))


def permute_columns_(q, n, order, block, grid):
    """Route whole eigenvector columns; row ownership never changes."""
    # `order` comes from stable argsort of all-reduced Rayleigh values.
    order = order.detach().cpu().tolist()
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
        if not nr or not nc or nr * nc >= n * n or work.stride() != (1, nr):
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

            for key in ("use_ccl",):
                value = C.c_int()
                self.lib.elpa_get_integer(handle, key.encode(), C.byref(value), C.byref(error))
                self.check(error.value, "get " + key)
                options[key] = value.value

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

            options.update(
                precision="torch.float32", entry_point="elpa_eigenvectors_float",
                output_precision="torch.float32", eigenvalue_precision="torch.float32"
            )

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
                 dtype=None, solver=1, *, groups=None, precision='fp32', streams=None):
        if precision != 'fp32' or dtype not in (None, torch.float32) or solver != 1:
            raise ValueError("TPBootstrap supports FP32 ELPA1 only")

        if comm.size not in (2, 4, 8):
            raise ValueError("Two, four or eight ranks required")

        if grid is None:
            grid = {2: (1, 2), 4: (2, 2), 8: (2, 4)}[comm.size]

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
        self.dtype, self.precision = torch.float32, 'fp32'
        self.solver = ELPA(library)

        # All ranks participate in both Gram communication sequences.
        self.owns_groups = groups is None
        self.groups = ([dist.new_group(list(range(self.world))) for _ in range(2)]
                       if groups is None else groups)

        self.streams = streams if streams is not None else [torch.cuda.Stream() for _ in range(2)]
        self.delivery_stream = torch.cuda.Stream()

        # Gram matrices persist in BC storage; Q will be delivered in TP storage.
        self.grams = [allocate(n, block, grid, self.dtype) for n in shape]
        self.state = {"Q": None, "ready": False}
        self.rotation = None
        self.scalar_cache = {}
        self._gram_indices = {}
        self._gram_beta_configuration = None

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

    def gram_tiles(self, g, side, beta):
        """Complete one bounded column panel, delivered directly to its BC owners."""
        n, b, grid = self.shape[side], self.block, self.grid
        group, stream = self.groups[side], self.streams[side]
        target = self.grams[side]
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
                self._gram_indices[key] = row_index, send_rows, owned, receive_rows, {}, {}

            row_index, send_rows, owned, receive_rows, workspaces, splits = self._gram_indices[key]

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

    def form_grams(self, gradient, beta=.95):
        """Update both BC Gram matrices using an already prepared TP gradient."""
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

        # Alternate panels from the left and right Grams to enable overlap.
        jobs = [self.gram_tiles(gradient, side, beta) for side in range(2)]
        while jobs:
            jobs = [job for job in jobs if next(job, False) is not False]

        # ELPA and later rotations must see both completed Gram updates.
        for stream in self.streams:
            stream.synchronize()

        # Collective failure decision: do not let one rank enter ELPA alone.
        finite = (torch.isfinite(self.grams[0]).all()
                  & torch.isfinite(self.grams[1]).all()).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)

        if not finite.item():
            raise ValueError("Nonfinite Gram values")

        return self.grams

    # Initial bases: normalize Gram -> ELPA -> sort -> BC-to-TP delivery.
    def product(self, a, q, n):
        """BC Gram-times-BC eigenbasis product for Rayleigh ordering.

        Uses n-by-block temporary panels, never a full replicated basis.
        """
        out = allocate(n, self.block, self.grid, torch.float32)
        rows, cols = indices(n, self.block, self.grid, self.rank)
        rr = torch.tensor(rows, device=q.device)
        cc = torch.tensor(cols, device=q.device)

        for start in range(0, n, self.block):
            width = min(self.block, n - start)
            owned = [j for j, col in enumerate(cols) if start <= col < start + width]
            positions = cc[owned] - start

            # Assemble one panel of Q, then sum contributions to A @ panel.
            panel = torch.zeros((n, width), dtype=torch.float32, device=q.device)
            panel[rr[:, None], positions[None, :]] = q[:, owned]
            dist.all_reduce(panel)

            partial = torch.zeros_like(panel)
            partial[rr] = a @ panel[cc]
            dist.all_reduce(partial)

            out[:, owned] = partial[rr[:, None], positions[None, :]]

        return out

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

    def deliver(self, q, n):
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
        return output

    def finish_basis(self, s, q, n, exponent):
        """Order ELPA eigenvectors using original-Gram FP32 Rayleigh values.

        ELPA input was negated/scaled; original-Gram estimates retain the
        expected ordering, independent of native eigenvalue scaling.
        """
        aq = self.product(s, q, n)
        _, cols = indices(n, self.block, self.grid, self.rank)
        estimates = torch.zeros((2, n), dtype=self.dtype, device="cuda")
        estimates[0, list(cols)] = (q*aq).sum(0)
        estimates[1, list(cols)] = q.square().sum(0)
        dist.all_reduce(estimates)
        values = estimates[0]/estimates[1]
        # Stable exact ordering: eigenvectors remain block-cyclic until delivery.
        order = torch.argsort(values, descending=True, stable=True)
        permute_columns_(q, n, order, self.block, self.grid)
        values = values[order]
        return q, values, dict(validation='disabled', exponent=exponent)

    def eigenbasis(self, s, n, native_timings=False):
        work, exponent = self.normalized_input(s)
        q, values, options = self.solver.solve(work, n, self.block, self.grid, self.comm, native_timings)
        del work
        q, values, report = self.finish_basis(s, q, n, exponent)
        report.update(native_options=options, input_exponent=exponent, precision=self.precision)
        return q, values, report

    def run(self, gradient, beta=.95):
        """First gradient only: initialize Grams, eigensolve, deliver TP Q.

        Each output Q is a TP shard. Grams remain block-cyclic.
        """
        if self.state["ready"]:
            raise RuntimeError("Bootstrap is single-use; recurring SOAP is outside this component")
        self.form_grams(gradient, beta)
        outputs, diagnostics, values = [], [], []
        deliveries = []
        for s, n in zip(self.grams, self.shape):
            # ELPA returns a BC basis, then delivery converts it to TP.
            q, w, report = self.eigenbasis(s, n)
            diagnostics.append(report)
            values.append(w)
            ready = torch.cuda.Event()
            ready.record()
            self.delivery_stream.wait_event(ready)
            with torch.cuda.stream(self.delivery_stream):
                outputs.append(self.deliver(q, n))
                end = torch.cuda.Event()
                end.record()
                q.record_stream(self.delivery_stream)
            deliveries.append(end)
            del q
        for end in deliveries:
            end.synchronize()

        self.state.update(Q=outputs, eigenvalues=values, ready=True)
        self.last_bootstrap = diagnostics
        return self.state

    def close(self):
        if self.owns_groups:
            for group in self.groups:
                dist.destroy_process_group(group)
        self.solver.close()

