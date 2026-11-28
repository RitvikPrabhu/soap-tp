"""Small generated-input check: run with MPI, one visible ROCm GPU per rank.

ELPA_LIBRARY and SOAP_BLOCKED_PANEL_LIBRARY must name source-built libraries.
The optimizer's runtime eigenpair/QR quality checks are disabled. This example
checks bootstrap quality and checkpoint continuation explicitly, outside timing.
"""
from datetime import timedelta
import os
from pathlib import Path
import socket
import tempfile

import torch
import torch.distributed as dist
from mpi4py import MPI
from soap_tp import DistributedSOAP, TPBootstrap, blocked_qr


def check_qr(comm):
    """Wrap actual native QR only in this untimed correctness example."""
    native = blocked_qr.householder
    def checked(work, q, n, rows, cols, block):
        axis = 0 if len(cols) == n else 1
        a = torch.cat(comm.allgather(work.cpu()), dim=axis).double()
        receipt = native(work, q, n, rows, cols, block)
        full_q = torch.cat(comm.allgather(q.cpu()), dim=axis).double()
        r = torch.cat(comm.allgather(work.cpu()), dim=axis).double().triu()
        residual = torch.linalg.vector_norm(full_q@r-a)
        orth = torch.linalg.vector_norm(full_q.T@full_q-torch.eye(n))
        norm = torch.linalg.vector_norm(a)
        assert residual <= 2e-6+2e-4*norm, residual
        if norm > 0:
            assert residual/norm <= 2e-4, residual/norm
        assert orth <= 2e-6+2e-4*n**.5, orth
        return receipt
    blocked_qr.householder = checked


def check_bootstrap(comm, library):
    # Zero/repeated spectra, rank deficiency, tiny FP32 norms, and the explicit
    # FP64 bootstrap path exercise our retained ELPA fixes on small inputs.
    for precision, dtype in (('fp32', torch.float32), ('fp64', torch.float64)):
        for magnitude in (0., 1., 2**-60):
            full = torch.ones((32, 40), dtype=dtype)*magnitude
            local = full[32*comm.rank//comm.size:32*(comm.rank+1)//comm.size].cuda()
            b = TPBootstrap((32, 40), 0, library, comm, block=2, precision=precision)
            state = b.run(local, beta=.91)
            for side, n in enumerate((32, 40)):
                q = torch.cat(comm.allgather(state['Q'][side].cpu())).double()
                g = full.double()
                gram = g@g.T if side == 0 else g.T@g
                values = (q*(gram@q)).sum(0)
                error = torch.linalg.vector_norm(gram@q-q*values)
                scale = torch.linalg.vector_norm(gram)*torch.linalg.vector_norm(q)
                assert error <= 2e-4*scale, (precision, magnitude, error, scale)
                assert torch.linalg.vector_norm(q.T@q-torch.eye(n)) < 2e-3
            b.close()


def main():
    comm = MPI.COMM_WORLD
    rank, world = comm.rank, comm.size
    if world not in (2, 4, 8):
        raise ValueError('Launch 2, 4 or 8 MPI ranks, each with one visible GPU')
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    address = comm.bcast(socket.gethostbyname(socket.gethostname()) if rank == 0 else None)
    if rank == 0:
        with socket.socket() as sock:
            sock.bind(('', 0))
            port = sock.getsockname()[1]
    else:
        port = None
    port = comm.bcast(port)
    dist.init_process_group('nccl', init_method=f'tcp://{address}:{port}',
                            rank=rank, world_size=world, timeout=timedelta(seconds=120))
    check_qr(comm)
    library = os.environ['ELPA_LIBRARY']
    check_bootstrap(comm, library)
    # Actual zero/tiny QR inputs catch inactive-reflector and scaling mistakes.
    for axis in (0, 1):
        owned = list(range(32*rank//world, 32*(rank+1)//world))
        rows, cols = (owned, list(range(32))) if axis == 0 else (list(range(32)), owned)
        for magnitude in (0., 2**-120):
            full = (torch.eye(32)+torch.ones(32, 32)/64)*magnitude
            work = (full[owned] if axis == 0 else full[:, owned]).contiguous().cuda()
            blocked_qr.householder(work, torch.empty_like(work), 32, rows, cols, 8)
    shape = (64, 96)
    for axis in (0, 1):
        lo, hi = shape[axis]*rank//world, shape[axis]*(rank+1)//world
        def shard(x):
            return (x[lo:hi] if axis == 0 else x[:, lo:hi]).contiguous().cuda()
        generator = torch.Generator().manual_seed(42)
        p = torch.nn.Parameter(shard(torch.randn(shape, generator=generator)/32))
        def create(parameter):
            return DistributedSOAP([parameter], layouts={parameter:(shape, axis)},
                elpa_library=library, mpi_comm=comm, block_size=4, rotation_width=16,
                refresh_interval=2, betas=(.83, .97), shampoo_beta=.91)
        optimizer = create(p)
        gradient = torch.randn(shape, generator=generator)/16
        p.grad = shard(gradient)
        optimizer.step()
        # Reconstruct tiny reference matrices ONLY in this check, never in SOAP.
        saved = optimizer.state_dict()['state'][0]
        for side, n in enumerate(shape):
            local = saved['Q'][side]
            pieces = comm.allgather(local)
            q = torch.cat(pieces, dim=axis).double()
            g = gradient.double()
            gram = g@g.T if side == 0 else g.T@g
            values = (q*(gram@q)).sum(0)
            residual = torch.linalg.vector_norm(gram@q-q*values)/(torch.linalg.vector_norm(gram)*torch.linalg.vector_norm(q))
            orth = torch.linalg.vector_norm(q.T@q-torch.eye(n))
            assert residual < 2e-4 and orth < 2e-6+2e-4*n**.5, (residual, orth)
        for _ in range(2):
            p.grad = shard(torch.randn(shape, generator=generator)/16)
            optimizer.step()
        # Serialized state must reproduce the next ordinary update exactly.
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'optimizer.pt'
            torch.save(optimizer.state_dict(), checkpoint)
            restored_p = torch.nn.Parameter(p.detach().clone())
            restored = create(restored_p)
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            gradient = shard(torch.randn(shape, generator=generator)/16)
            p.grad, restored_p.grad = gradient.clone(), gradient.clone()
            optimizer.step()
            restored.step()
            assert torch.equal(p, restored_p)
            for key in ('M', 'V'):
                assert torch.equal(optimizer.state[p][key], restored.state[restored_p][key])
            restored.close()
        optimizer.close()
        if rank == 0:
            print(f'PASS axis={axis}: bootstrap, ordinary, refresh and checkpoint continuation', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
