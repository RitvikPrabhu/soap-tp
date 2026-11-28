# SOAP-TP

Tensor-parallel SOAP for row- or column-sharded matrices. Uses FP32, ELPA for
the initial eigendecomposition, and a HIP Householder kernel for QR refreshes.
Parameters, moments and bases stay sharded; Grams use a 2D block-cyclic layout.

## Install

Requires Linux, AMD ROCm, Python >=3.10, PyTorch >=2.6, mpi4py >=4, and matching
MPI C/C++/Fortran compilers. Native builds need CMake, Autoconf >=2.71, Automake,
Libtool, Make, Git and patch. Select your site's compiler/MPI/ROCm environment
before installing. On Frontier, also run `module load autoconf/2.72`.

Tested with Python 3.12, PyTorch 2.10.0+rocm7.0, mpi4py 4.1.2, ROCm 7.0.2,
gfx90a and Cray MPICH. Use the ROCm wheel for your machine and build mpi4py
against the active MPI; `--no-deps` keeps pip from replacing this stack.

```bash
git clone --recurse-submodules git@github.com:RitvikPrabhu/soap-tp.git
cd soap-tp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/rocm7.0
python -m pip install --no-binary=mpi4py mpi4py==4.1.2
python -m pip install --no-deps .
```

Build the native libraries where site policy permits. Replace the ROCm path
below; on Frontier use `cc`, `CC`, `ftn` instead of `mpicc`, `mpicxx`, `mpifort`.

```bash
export GPU_ARCH=gfx90a
export ROCM_PATH=/path/to/rocm
export PATH="$ROCM_PATH/bin:$PATH"
export CC=mpicc CXX=mpicxx FC=mpifort
./scripts/build_native.sh

export ELPA_LIBRARY="$PWD/build/elpa-install/lib/libelpa.so"
export SOAP_BLOCKED_PANEL_LIBRARY="$PWD/build/libblocked_panel_qr.so"
export LD_LIBRARY_PATH="$PWD/build/elpa-install/lib:$PWD/build/math-install/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

`patches/elpa-soap.patch` contains our ELPA fixes; the build applies it automatically.
The script builds the pinned OpenBLAS/ScaLAPACK submodules, copies and builds
ELPA, then builds the QR kernel, leaving the submodules untouched. Use a fresh
build directory (`elpa-source` must not already exist).

`BUILD_JOBS` defaults to 1. Set an absolute `MATH_PREFIX` to reuse MPI/compiler-
compatible OpenBLAS/ScaLAPACK libraries, or `SOAP_TP_BUILD_ROOT` and `ELPA_PREFIX`
to change output locations; adjust the library paths above accordingly. Keep
installed libraries at their link-time paths. MPI, Fortran and ROCm shared
libraries must also be on the loader path.

## Run

On one allocated Frontier node, from the repo with the library paths set:

```bash
example="$PWD/examples/train.py"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29500
cd /tmp
srun -N1 -n8 -c7 --gpus-per-task=1 --gpu-bind=closest python "$example"
```

The example optimizes a small row-sharded quadratic problem. Use 2, 4 or 8
ranks with matching Torch and MPI worlds, each seeing one distinct GPU. Import
Torch before mpi4py: importing MPI first can load conflicting HIP/HSA runtimes
with this stack. For other launchers, use a rendezvous address and port reachable
by all ranks.

After initializing both worlds, create the optimizer with each parameter's
global shape and sharding axis:

```python
import torch
from mpi4py import MPI
from soap_tp import DistributedSOAP

optimizer = DistributedSOAP(
    [weight], layouts={weight: ((rows, cols), axis)},
    elpa_library=elpa_library, mpi_comm=MPI.COMM_WORLD,
    rotation_width=512, refresh_interval=10,
)
optimizer.step()
optimizer.close()
```

`axis` is 0 for row sharding or 1 for column sharding. Parameters and gradients
must be FP32; replicated vectors use `axis=None` and ordinary Adam updates.
All ranks must use the same parameter order. Keep `rotation_width` smaller
than both matrix dimensions. The first gradient initializes the bases without
updating weights. Checkpoints are rank-local: save model weights separately
and restore with the same ranks, layouts and parameter order.

## Source

- `src/soap_tp/soap.py`: SOAP update and PyTorch optimizer interface.
- `src/soap_tp/bootstrap.py`: Gram construction and ELPA bootstrap.
- `src/soap_tp/fp32.py`: FP32 coefficients and bias correction.
- `src/soap_tp/blocked_qr.py` and `src/soap_tp/csrc/blocked_panel_qr.hip`: QR refresh.

The full optimizer supports ROCm/FP32 only; FP64 is available for bootstrap
separately. Other machines need their own checks. Runtime bootstrap eigenpair
and QR residual/orthogonality checks are disabled by default; native status and
layout checks remain active.
