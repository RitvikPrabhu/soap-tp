# soap-tp

## Getting started

Clone with the pinned native-library submodules:

```bash
git clone --recurse-submodules https://github.com/RitvikPrabhu/soap-tp.git
cd soap-tp
python3 -m venv .venv
source .venv/bin/activate
```

Load the site's compiler, MPI and GPU modules, and install the appropriate
PyTorch wheel before installing `requirements.txt`. Follow [BUILD.md](BUILD.md)
for Python dependencies, native libraries, bindings and source-tree imports.
The native TP SOAP path below additionally requires ROCm, its explicit panel
library, and a validated ELPA1 library; the CPU/CUDA low-level build profiles do
not qualify that path.

## Functional SOAP and PyTorch interface

The functional core and PyTorch interface implement native TP full-factor SOAP,
not the older BC/SLATE update. Numerical qualification does not establish
independent cold-window performance parity or tuned time-to-quality superiority.

`src/soap_tp/soap.py` contains the mathematical update, native TP rotations,
owner products, QR refresh, and a thin `torch.optim.Optimizer` interface.
`bootstrap.py` owns Gram construction, ELPA initialization, cluster
canonicalization and basis delivery, without automatic repair or promotion. Its selected
path uses the full TP communicator and eager, completed-stream basis delivery;
unused disjoint-team and delayed-delivery dispatch options have been removed.
Native panel/T QR kernels remain specialized in `blocked_qr.py` and its HIP
source; they are not replaced by SLATE.

Initialize Torch WORLD and MPI with identical ranks, and set
`SOAP_BLOCKED_PANEL_LIBRARY` to the qualified native panel/T library **before
importing** the package. Gradients must already be complete local TP shards.

```python
from soap_tp import DistributedSOAP

# Explicit metadata for every parameter; replicated vectors use axis=None.
layouts = {parameter: (global_matrix_shape, shard_axis)}
optimizer = DistributedSOAP(
    [parameter], layouts=layouts, elpa_library=elpa_library,
    mpi_comm=mpi_comm, lr=3e-4, refresh_interval=10,
    process_grid=(2, 4),
)
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()  # First gradient bootstraps; it does not change weights.
```

Standard parameter-group hyperparameters and closures are supported. The
interface retains the qualified adapter's coordinated missing-gradient checks,
replicated-vector averaging and global gradient clipping (`clip_norm=1`,
`grad_scale=1` by default). `last_step` reports skips and parameter counts;
its diagnostic gradient norm is not copied to CPU. `step` returns
the closure loss or None. Replicated matrices and arbitrary TP subgroups are
not supported. All ranks must visit parameters/groups in the same order.

For square matrices with TP=8, grid 2×4 and dimension 1024–16384, automatic
Gram blocks use `min(512, n//4)` and refresh uses native QR panels of width 64.
Rotation width remains 512. Explicit `block_size` and `rotation_width` take
precedence; other layouts and sizes retain the earlier automatic Gram and QR
defaults. The rule was qualified at 1024/6144/8192/16384, both orientations,
with measured refresh intervals 3 and 10; intermediate sizes interpolate the
rule rather than constituting separately measured optima. The source-count
model ranked the tested holdout candidates correctly, but absolute prediction
errors reached 53%; extrapolation and training convergence are not established.

Microbenchmarks can call the **same** algorithm directly, without the interface:

```python
from soap_tp import TPBootstrap, soap_step

bootstrap = TPBootstrap(global_shape, shard_axis, elpa_library, mpi_comm,
                        block=256, grid=(2, 4), solver=1)
state = {}
soap_step(parameter, unscaled_clipped_gradient, state, bootstrap=bootstrap,
          rotation_width=512, refresh_interval=10, lr=3e-4)
```

The actual recurrence is forward rotation → Adam → reverse/update/decay →
momentum reverse → Gram EMA → optional QR refresh/variance permutation →
momentum forward. Do not move refresh ahead of the parameter update or cancel
the finite-precision momentum round trip. Bootstrap residual and full-Q
orthogonality validation is intentionally disabled; Rayleigh refinement, stable
exact-key sorting and start-anchored eigenvalue grouping/canonicalization remain.
The eigenpair validator remains available for explicit offline/test use.
Refresh reconstruction/orthogonality checks are also intentionally disabled;
their checking code remains commented in `refresh_qr`. Native QR failures still
prevent basis publication. The power product, QR, ordering and variance
permutation are unchanged.

### Ownership, precision and checkpoints

- Parameters, moments and full square bases stay native ROW/COL TP shards;
  Grams stay 2D block-cyclic. Bootstrap performs the required one-time BC→TP
  basis delivery. Recurring QR has no full-layout conversion or global gather.
- Full optimizer weights, gradients, moments, Grams, bases and validation
  tensors are FP32; FP16/BF16/FP64 optimizer inputs are rejected. Select the
  ordinary ELPA library explicitly: FP32 bootstrap calls its single-precision
  API. Vendor-internal arithmetic is outside this repository's precision
  boundary. Explicit `precision='fp64'` bootstrap remains separate; full FP64
  optimizer refresh and automatic precision fallback are unsupported.
- Native matrix SOAP currently supports 2/4/8 ranks; P1 admission is unsupported
  by the qualified native path. Uneven TP shards are supported when every ELPA
  process owns nonempty BC rows/columns. Both 2×4 and 4×2 grids require testing.
- `optimizer.state_dict()` contains rank-local tensor state and parameter-group
  metadata, not live MPI/ELPA handles or gathered matrices. Save the model's
  local state separately. Restore into a fresh optimizer with the same rank,
  world size, layout and parameter order. Repartitioned restart is unsupported.
  Automatic-block checkpoints retain their serialized Gram ownership even if
  defaults have changed; explicit block/grid mismatches are still rejected.
- Completed-return boundaries and native error checks are retained. Duplicate
  same-dtype FP32 rotation-wrapper waits and two stage-timing-only waits are
  disabled; conversion/FP64 completion, Gram stream handoffs and QR fences remain.
  `state['times']` reports nonexclusive host wall intervals: `local_adam_enqueue`,
  `reverse_and_weights_host` and `moment_reverse_host` must not be interpreted
  as isolated completed GPU-stage times.
  Bootstrap and refresh diagnostics explicitly report validation as disabled,
  with absent residual/orthogonality metrics rather than fabricated passes.
  Diagnostic-only refresh order/estimate CPU copies are also disabled; actual
  ordering and variance permutation still run on the normal numerical path.
  Bad eigenpair/QR numerical results are no longer rejected by these checks.
  Explicit eigenpair validation uses scaled FP32 norms, not double-precision
  accumulators.
  Torch peaks do not measure all native ELPA/BLAS memory.

Training examples and qualification artifacts are local research material, not
part of the core checkout. Numerical qualification and optimizer timings do not
establish a training time-to-quality result.

Independent native fresh/warm factorization trajectories have shown an
unresolved Q/M mismatch. Passing controlled same-state restart and numerical
quality checks does not establish byte equivalence of independently computed
bases. Optimizer timings do not resolve this limitation.

Older `soap_tp.ops` operations remain available for historical low-level tests
and comparisons. The new SOAP core does not dispatch to their SLATE rotation,
QR or repeated TP↔BC redistribution paths.

## Tests

The public CPU contract and precision checks need no native bindings:

```bash
python -m pytest tests/unit/test_distributed_soap.py tests/unit/test_bootstrap_precision.py
```

After building the optional ELPA/SLATE bindings, run the complete suite with
`python -m pytest tests/unit`. Multi-rank/native GPU cases require their
matching runtime and skip when those prerequisites are absent. The maintained
GitHub workflow also builds CPU native dependencies and runs the full suite.
Historical plotting/training wrappers and paper sources are not runtime
dependencies and are not part of the lean checkout.
