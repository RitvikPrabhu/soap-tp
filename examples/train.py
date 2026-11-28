"""One-node row-sharded optimization example; one visible ROCm GPU per rank.

Set MASTER_ADDR, MASTER_PORT, ELPA_LIBRARY and SOAP_BLOCKED_PANEL_LIBRARY.
Launch with 2, 4 or 8 matching MPI/Torch ranks after installing soap_tp.
"""
import os

import torch
import torch.distributed as dist
from mpi4py import MPI
from soap_tp import DistributedSOAP

comm = MPI.COMM_WORLD
torch.cuda.set_device(0)
dist.init_process_group('nccl', init_method='env://',
                        rank=comm.rank, world_size=comm.size)
shape = (64, 96)
lo, hi = shape[0]*comm.rank//comm.size, shape[0]*(comm.rank+1)//comm.size
weight = torch.nn.Parameter(torch.randn(hi-lo, shape[1], device='cuda'))
optimizer = DistributedSOAP(
    [weight], layouts={weight: (shape, 0)}, mpi_comm=comm,
    elpa_library=os.environ['ELPA_LIBRARY'], rotation_width=16,
    refresh_interval=10, lr=.01,
)
for step in range(12):
    optimizer.zero_grad(set_to_none=True)
    loss = weight.square().sum()/(shape[0]*shape[1])
    loss.backward()
    optimizer.step()
    global_loss = loss.detach().clone()
    dist.all_reduce(global_loss)
    if comm.rank == 0:
        print(f'{step}: loss={global_loss.item():.6f}', flush=True)
optimizer.close()
dist.destroy_process_group()
