# Build and run

## Supported environment

Use Linux with AMD ROCm, an MPI C/C++/Fortran toolchain, CMake, Autoconf,
Automake, Libtool, Make, Git, patch and Python >=3.10. Select the compiler/MPI
and GPU architecture for your machine before building; scripts do not load
modules or choose an MPI implementation. ELPA requires Autoconf >=2.71
(Frontier provides `module load autoconf/2.72`; the system 2.69 is too old).
Torch and mpi4py must use a compatible MPI/runtime environment. Each launched rank must see one distinct GPU.

The tested Frontier stack is Python 3.12, PyTorch 2.10.0+rocm7.0, mpi4py 4.1.2,
ROCm 7.0.2, gfx90a and Cray MPICH. Other compatible machines require their own
numerical and performance check; CPU tests are not GPU-stack qualification.

Pinned public source revisions (also recorded by Git submodules):

- ELPA: `202e14d535cb07e1193fdc5e5cea726eb5faa44f` plus `patches/elpa-soap.patch`.
- OpenBLAS: `62bcfb0dc9f1cfa685fc04135c50e2780c303137`.
- ScaLAPACK: `3e0da655fb07de5f1d76d6afb43f16ae17ca98c4`.

ELPA uses rocSOLVER/rocBLAS and static OpenBLAS/ScaLAPACK. The patched source
must be rebuilt with the target machine's toolchain; no private binaries are
shipped. The custom QR panel uses HIP, not SLATE. CUDA/CPU native backends and
the old pybind/low-level duplicate APIs are not part of this implementation.

## Python package

```bash
 git clone --recurse-submodules git@github.com:RitvikPrabhu/soap-tp.git
 cd soap-tp
 python3 -m venv .venv
 source .venv/bin/activate
 python -m pip install --upgrade pip setuptools wheel
 # Select a ROCm wheel compatible with the machine, before installing SOAP.
 python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/rocm7.0
 # Compile mpi4py against the active MPI rather than accepting a generic MPI wheel.
 python -m pip install --no-binary=mpi4py mpi4py==4.1.2
 python -m pip install --no-deps .
 python -m pip install 'pytest>=8'
```

The wheel needs no native Python extension or pybind headers. `--no-deps`
keeps pip from silently replacing the explicitly selected Torch/MPI stack.
The source checkout, not just the Python wheel, contains the native build and
patch inputs. The wheel includes the HIP panel source.

## Patched ELPA and panel kernel

```bash
 export GPU_ARCH=gfx90a
 export ROCM_PATH=/path/to/rocm
 export PATH="$ROCM_PATH/bin:$PATH"
 export CC=mpicc CXX=mpicxx FC=mpifort
 export BUILD_JOBS=8
 ./scripts/build_native.sh
 export ELPA_LIBRARY="$PWD/build/elpa-install/lib/libelpa.so"
 export SOAP_BLOCKED_PANEL_LIBRARY="$PWD/build/libblocked_panel_qr.so"
 export LD_LIBRARY_PATH="$PWD/build/elpa-install/lib:$PWD/build/math-install/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Use your site's compiler wrappers (for example `cc`, `CC`, `ftn`) instead of
`mpicc`, `mpicxx`, `mpifort` when required. Run compilation and GPU checks on a
compute node when site policy requires it. `BUILD_JOBS=1` is the conservative
choice for Fortran module dependencies.

The script builds pinned math libraries by default. Set an **absolute**
`MATH_PREFIX` to reuse already-built OpenBLAS/ScaLAPACK static libraries linked
to the same MPI/compiler ABI. Set absolute `SOAP_TP_BUILD_ROOT` and/or
`ELPA_PREFIX` for other output locations. A build root must not already contain
`elpa-source`; use a fresh root rather than layering patches onto unknown
source. Upstream submodules remain unchanged. This is a ROCm ELPA1 recipe, not
a claim that an arbitrary external ELPA installation is equivalent.

Before running, check the resolved libraries and record the native identities:

```bash
 ldd "$ELPA_LIBRARY"
 ldd "$SOAP_BLOCKED_PANEL_LIBRARY"
 sha256sum "$ELPA_LIBRARY" "$SOAP_BLOCKED_PANEL_LIBRARY"
```

The dynamic loader must also find your MPI, Fortran and ROCm shared libraries.
Retain the installed prefixes used at link time. With the tested Torch wheel
and GPU-aware Cray MPI, import `torch` before `from mpi4py import MPI`, as the
example does. Importing MPI first loads system HIP/HSA before Torch's bundled
copies and made all ranks report no HIP GPUs in the paired initialization check.

## Check an installed package

CPU checks do not need ELPA, HIP or an MPI launcher:

```bash
 python -m pytest -q tests/unit -k 'not empty_tp_ownership'
```

The empty-TP-ownership test launches eight CPU Gloo workers; run the complete
suite only where local process policy permits it. On allocated GPUs, launch
the generated-input example with 2, 4 or 8 ranks and one visible GPU per rank.
For Frontier's Slurm launcher:

```bash
 check_script="$PWD/examples/check_tp.py"
 cd /tmp
 srun -N1 -n8 -c7 --gpus-per-task=1 --gpu-bind=closest \
     python "$check_script"
```

On other systems use the site's MPI launcher and GPU assignment. The example
uses the installed `soap_tp`, not a research directory or editable-source
fallback. It checks both sharding layouts, actual ELPA bootstrap quality,
actual native QR reconstruction/orthogonality and checkpoint continuation.
It is a correctness check, **not** a clean performance measurement: it gathers
only tiny check matrices and performs FP64 reference calculations on CPU.
Default optimizer runtime quality validation remains disabled as documented
in README.md. There are no automatic precision or solver fallbacks.
