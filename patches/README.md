# ELPA changes used by SOAP

`elpa-soap.patch` applies to public ELPA commit
`202e14d535cb07e1193fdc5e5cea726eb5faa44f` (2026.02.002). It reproduces the
numerical source used for the qualified ROCm ELPA1 implementation, including
`src/GPU/ROCm/elpa_stedc_normalize.h`. The build script copies upstream source
and applies the patch with zero fuzz; it does not change the submodule.

The six additions have distinct numerical or lifetime responsibilities:

1. Normalize real rocSOLVER STEDC's tridiagonal D/E by a power of two before
   solving, then restore D/E. Both float and double dispatch use the handle's
   stream. The exponent remains alive until both kernels finish (`hipFree`).
2. Clear inactive Householder reflector slots before reusing GPU storage.
3. Free ELPA1's `hvb_dev` workspace after eigenvector back-transformation.
4. Recompute tiny single-precision Householder norms on scaled data, preserving
   the existing real/single, GPU, non-CCL compile/runtime guards.
5. Scale divide-and-conquer deflation tolerance by eigenvalues, not the
   dimensionless update vector, matching LAPACK LAED8.
6. Add the normalization header required by the modified ROCm dispatch.

These are retained numerical fixes, not a new solver or a general vendor
refactor. Upstream source and license notices remain intact. The patch does
not certify the internal precision of rocSOLVER/rocBLAS. Runtime quality checks
in our Python bootstrap/QR refresh are disabled; the runnable check evaluates
actual eigenpair and QR residuals/orthogonality outside performance clocks.
