"""FP32 bootstrap for tensor-parallel SOAP.

TP gradient -> block-cyclic Grams -> eigenvectors -> TP eigenbases.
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
                 rank_reduction=False, coupled_gram=False):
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
        self.dtype = torch.float32
        self.solver = ELPA(library)
        self.rank_reduction = rank_reduction
        self.coupled_gram = coupled_gram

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
        rows, cols = indices(n, self.block, self.grid, self.rank)
        return (torch.tensor(rows, device=device, dtype=torch.long),
                torch.tensor(cols, device=device, dtype=torch.long))

    def _bc_product(self, a, x, transpose=False):
        """BC matrix times a replicated skinny panel; no dense Gram gather."""
        rows, cols = self._bc_indices(x.shape[0], x.device)
        out = torch.zeros_like(x)
        if transpose:
            out[cols] = a.T @ x[rows]
        else:
            out[rows] = a @ x[cols]
        dist.all_reduce(out)
        return out

    def _bc_columns(self, q, n, start, stop):
        rows, cols = self._bc_indices(n, q.device)
        take = (cols >= start) & (cols < stop)
        panel = q.new_zeros((n, stop-start))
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
        """Write the full BC eigenbasis, generating complement columns in panels.

        The supplied eigenvectors are NOT replaced with the QR vectors.
        """
        k = u.shape[1]
        rows, cols = self._bc_indices(n, gram.device)
        out = torch.empty_like(gram)
        active = cols < k
        out[:, active] = u[rows[:, None], cols[active][None, :]]
        # Bound workspace even for a one-process-column grid.
        width = min(self.block, max(1, n//2))
        tail = torch.where(~active)[0]
        for j in range(0, tail.numel(), width):
            positions = tail[j:j+width]
            eye = gram.new_zeros((n, positions.numel()))
            eye[cols[positions], torch.arange(positions.numel(), device=gram.device)] = 1
            out[:, positions] = torch.ormqr(factors, tau, eye, left=True, transpose=False)[rows]
        return out

    def _range_ok(self, a, q, seed):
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
        for k in (width, width+16):
            if k > n//2:
                break
            y = self._bc_product(a, self._random(a, n, k, 12345))
            qr = self._shared_qr(y)
            if qr is None:
                break
            factors, tau = qr
            q = torch.linalg.householder_product(factors, tau)
            if not self._range_ok(a, q, 54321):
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

    def _gradient_product(self, f, v, large_side):
        """F @ V, where F is G or G.T with its original TP ownership."""
        n = self.shape[large_side]
        if self.axis == large_side:
            lo, hi = interval(n, self.rank, self.world)
            out = f.new_zeros((n, v.shape[1]))
            out[lo:hi] = f @ v
        else:
            lo, hi = interval(v.shape[0], self.rank, self.world)
            out = f @ v[lo:hi]
        dist.all_reduce(out)
        return out

    def coupled_eigh(self, gradient, small_side, small_q, values, exponent):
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
        width = min(self.block, max(1, d//2))
        rows, cols = self._bc_indices(n, gram.device)
        out = torch.empty_like(gram) if k == n else None
        u = gram.new_empty((n, k)) if k < n else None
        for start in range(0, k, width):
            stop = min(k, start+width)
            v = self._bc_columns(small_q, d, start, stop)
            panel = self._gradient_product(f, v, large_side) / lam[start:stop].sqrt()
            if u is not None:
                u[:, start:stop] = panel
            else:
                take = (cols >= start) & (cols < stop)
                out[:, take] = panel[rows[:, None], (cols[take]-start)[None, :]]
        del f

        # The eigenvector identity is exact only in exact arithmetic. Test
        # orthogonality and individual Gram-normalized residuals in FP32.
        a = scale_power_two(gram, torch.tensor(exponent, device=gram.device))
        norm2 = a.square().sum()
        dist.all_reduce(norm2)
        norm = norm2.sqrt().clamp_min(torch.finfo(a.dtype).tiny)
        orth2 = a.new_zeros(())
        worst = a.new_zeros(())
        for start in range(0, k, width):
            stop = min(k, start+width)
            panel = u[:, start:stop] if u is not None else self._bc_columns(out, n, start, stop)
            inner = u.T @ panel if u is not None else self._bc_product(out, panel, transpose=True)
            inner[torch.arange(start, stop, device=a.device),
                  torch.arange(stop-start, device=a.device)] -= 1
            orth2 += inner.square().sum()
            residual = self._bc_product(a, panel)-panel*lam[start:stop]
            worst = torch.maximum(worst, (torch.linalg.vector_norm(residual, dim=0)/norm).amax())
        if not self._accept((orth2.sqrt() <= (2e-6+2e-4*math.sqrt(n))*.5) & (worst <= 2e-4)):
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
        self.form_grams(gradient, beta)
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

        if self.coupled_gram:
            small = 1 if self.shape[1] <= self.shape[0] else 0
            large = 1-small
            q, values, exponent = self.solve_gram(self.grams[small], self.shape[small], ceiling)
            other = self.coupled_eigh(gradient, small, q, values, exponent)
            deliver(small, q)
            del q, values
            if other is None:
                other, _, _ = self.solve_gram(self.grams[large], self.shape[large], ceiling)
            deliver(large, other)
            del other
        else:
            for side, (gram, n) in enumerate(zip(self.grams, self.shape)):
                q, _, _ = self.solve_gram(gram, n, ceiling)
                deliver(side, q)
                del q
        for end in deliveries:
            end.synchronize()
        self.state['Q'] = outputs
        return self.state

    def close(self):
        if self.owns_groups:
            for group in self.groups:
                dist.destroy_process_group(group)
        self.solver.close()
