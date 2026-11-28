# Tensor-parallel SOAP

Full-factor FP32 SOAP for native row- or column-sharded matrices. Parameters,
moments and eigenbases stay tensor-parallel; Gram matrices use ELPA's 2D
block-cyclic ownership. No full matrix is gathered by the optimizer.

The supported matrix path is ROCm, ELPA1 and the repository's HIP QR panel
kernel, with matching Torch WORLD / MPI WORLD on 2, 4 or 8 ranks. It is not a
CPU or CUDA matrix implementation. Replicated vectors use FP32 Adam coordinates.
Bootstrap can also explicitly select FP64; the complete optimizer is FP32 only.

See [BUILD.md](BUILD.md) for a clean install, the pinned ELPA patch/build, and
[examples/check_tp.py](examples/check_tp.py) for a small runnable check. There
are no mandatory pybind extensions or SLATE dependency.

## Read the algorithm

- `src/soap_tp/soap.py`: `soap_step` is the recurrence; `DistributedSOAP` adds
  parameter groups, gradient scaling/clipping and rank-local checkpoints.
  `TPRotation` performs the two sharded GEMMs in each direction.
- `src/soap_tp/bootstrap.py`: block-cyclic ownership, streamed Gram EMA, native
  ELPA calls, Rayleigh ordering and deterministic repeated-eigenvalue bases.
- `src/soap_tp/fp32.py`: typed coefficients, multiply-only integer powers and
  EMA operation ordering. Keep these operations in FP32 rather than replacing
  them with Python floating-point coefficients.
- `src/soap_tp/blocked_qr.py` and `csrc/blocked_panel_qr.hip`: bounded distributed
  Householder QR and compact-WY updates, with the actual native status checks.
- `patches/elpa-soap.patch`: only our changes to pinned upstream ELPA; their
  numerical and workspace-lifetime reasons are listed in `patches/README.md`.

The first gradient initializes bases and skips the parameter/moment update.
Later updates rotate the gradient, update Adam moments, rotate the update back,
apply the weight update and then weight decay. Momentum leaves old coordinates
on **every** update, including ordinary updates. Grams update before an optional
power-iteration QR refresh; variance follows the stable Rayleigh permutation,
not a dense change of basis. Momentum then enters the delivered coordinates.
Each step returns completed state, not merely enqueued GPU work.

## Public interface

After initializing matching Torch/MPI worlds, with one visible GPU per rank:

```python
import torch
from mpi4py import MPI
from soap_tp import DistributedSOAP

optimizer = DistributedSOAP(
    [weight], layouts={weight: ((global_rows, global_columns), shard_axis)},
    elpa_library=elpa_library, mpi_comm=MPI.COMM_WORLD,
    rotation_width=512, refresh_interval=10,
)
optimizer.step(grad_scale=1., clip_norm=1.)
checkpoint = optimizer.state_dict()  # Save model weights separately.
optimizer.close()
```

`shard_axis` is 0 or 1 for matrices; `None` is supported only for replicated
vectors. All ranks use identical parameter/group order. Matrix parameters and
gradients are FP32 CUDA-device tensors (Torch's ROCm device API). Panels must
be narrower than both global dimensions. TP8 with grid `(2,4)` uses Gram block
`min(512, min(shape)//4)` and QR panel 64 by default, including rectangular
shapes; other worlds/grids retain smaller blocks. Explicit Gram/rotation widths
remain available. Choose blocks so every ELPA rank owns rows and columns.

Checkpoints contain rank-local CPU copies plus ownership metadata. Restore
into a fresh optimizer with the same rank/world/layout/parameter order; a
checkpoint with automatic Gram sizing retains its saved block size.

## Validation policy

Runtime bootstrap eigenpair and recurring QR residual/orthogonality checks are
**disabled**, matching the starting implementation. Native status, layout,
precision, finite-Gram and distributed participation checks remain active.
`TPBootstrap.validate` is an explicit, optional eigenpair check, not called by
the default optimizer. The example checks actual bootstrap and QR quality
outside timing, and verifies serialized checkpoint continuation.

`soap_step(..., boundaries=True)` exposes intermediates for numerical tests;
it is off by default. Performance clocks and operation counters belong in the
caller/test, not the optimizer. No end-to-end FP32 certification of external
rocSOLVER/rocBLAS internals is claimed.
