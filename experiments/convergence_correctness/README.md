# Final-attention-output-projection convergence comparison

## Frontier setup and command

Run **one controller on the compute node**, in a one-node, eight-GCD batch allocation. A full study requires
separate authorization and a production QoS allocation; debug is for the tiny
diagnostic only. This command does not submit jobs or install dependencies.

```bash
module reset
module load PrgEnv-gnu cpe/26.03 rocm/7.0.2 craype-accel-amd-gfx90a
PY=/lustre/orion/gen150/scratch/ritvikp/soap-training-qwen3-20261203-v001/env/bin/python
DEPS=/lustre/orion/gen150/scratch/ritvikp/soap-convergence-correctness-M8Chlq/python
NATIVE=/lustre/orion/gen150/scratch/ritvikp/soap-fresh-start-20261202-v001/native
export PYTHONPATH="$DEPS:$PWD/src"
export LD_LIBRARY_PATH="$NATIVE/elpa-install/lib:$NATIVE/math-install/lib:${CRAY_LD_LIBRARY_PATH:-}:$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export ELPA_LIBRARY="$NATIVE/elpa-install/lib/libelpa.so.19.5.2"
export SOAP_BLOCKED_PANEL_LIBRARY="$NATIVE/libblocked_panel_qr.so"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
export HF_HUB_CACHE=/lustre/orion/gen150/scratch/ritvikp/huggingface/hub
# MIOpen SQLite databases and locks need node-local storage, not Lustre.
export TMPDIR=$(mktemp -d /tmp/soap-convergence.XXXXXX)
export MIOPEN_USER_DB_PATH="$TMPDIR/db" MIOPEN_CUSTOM_CACHE_DIR="$TMPDIR/kernels"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
trap 'rm -rf -- "$TMPDIR"' EXIT

"$PY" -B experiments/convergence_correctness/run.py \
  --upstream-soap /lustre/orion/gen150/scratch/ritvikp/soap-convergence-correctness-M8Chlq/upstream_soap.py \
  --output /lustre/orion/gen150/scratch/ritvikp/qwen38-convergence-run1
```

Defaults: `--model Qwen/Qwen3.8-27B --data wikitext-103-raw-v1 --steps 512
--batch-size 4 --sequence-length 512 --token-chunk 32 --validation-batches 8
--eval-every 10 --lr 3e-4`. Output must be new and external to Git checkouts.

`--model` accepts a dense Qwen3_5 Hub ID or local snapshot, without fixed
dimensions. The last text block must use full attention. The only trainable
weight is its `self_attn.o_proj.weight`, with no alternate-layer fallback.
For Qwen3.8-27B this is `model.language_model.layers.63.self_attn.o_proj.weight`,
5120×6144, giving 768 input columns per TP8 rank. TP8 requires W's columns
divisible by eight and a native-supported layout; unsupported inputs fail.
`--data` accepts a WikiText config or local
train/validation Parquet directory. A local snapshot root with exactly one
config is accepted; select a specific subdirectory when several configs exist.
Both splits and every numbered shard must exist. No data is recycled.

Inputs resolve on the controller **before srun**, using complete local files,
then the persistent Hub cache, then downloading missing requested inputs.
Normal Hub main/ref semantics are retained. `--cache` overrides `HF_HUB_CACHE`,
otherwise the Hub library follows `HF_HUB_CACHE`, `HF_HOME/hub`, or its normal
default. The script never replaces those environment settings with output paths.
`--offline` forbids downloads. Workers receive absolute local paths and never
resolve Hub inputs. No model, optimizer or numerical fallback is supplied.

## Computation and outputs

Preparation loads FP32 weights with bounded automatic placement (20 GiB/GCD,
64 GiB CPU, external offload), eval mode and KV cache off. `use_kernels=False`
selects Transformers' Torch implementation, with no automatic Hub kernel loading.
It caches the actual o_proj pre-hook input **after attention gating/reshape**,
the pre-attention residual from the input_layernorm pre-hook, and aligned
next-token targets. Each arm recomputes XWᵀ, adds that first residual once,
then applies frozen post-attention RMSNorm, the actual gated MLP, the second
residual, final RMSNorm and the head. Frozen tensors remain differentiable
with respect to o_proj; no MLP operations are detached or placed under no-grad
during gradient computation. Only necessary frozen tail weights are saved.
Only the first sample runs a live full/cached output/loss/dW check; the
frozen tail is transferred once per worker. Preparation exits before training.
Token chunks bound vocabulary logits and backward graphs; detached
loss sums stay on device until one final scalar read. Both RMSNorms use
**1 + weight**. TP8 column-shards W/dW and SUMs activations with identity backward
for replicated loss, with no ×8 factor and no full tensor gather to one GPU.

Original SOAP is unmodified `nikhilvyas/SOAP` at
`a1e553530fde97d0e6b307d7c82ac6d38b072340`; its file SHA256 is checked.
Its unmodified default `max_precond_dim=10000` covers both factors; larger
matrices fail clearly. Tests check both Gram and basis factors are active.
Its FP64 eigensolve retry is
explicitly rejected. Native TP1/TP8 use direct GPU ELPA1, no rank reduction or
coupled retry, FP32 native QR, blocks/rotation32 and grids (1,1)/(4,2).
All three use lr3e-4, betas .95/.95, Shampoo beta .95, eps1e-8, decay .01,
bias correction and refresh10. Batch0 initializes without updating W; `--steps`
counts actual updates after that. Each arm computes gradients from its own W.
Solver/basis/scalar differences remain genuine; trajectories need not agree.

CSV records training loss and initial/periodic/final validation versus actual
updates. `loss.png` uses distinct labels, lines and markers. Validation covers
the fixed leading batches, **not the full corpus**. Defaults cache roughly
47 GB of FP32 input/residual activations before model/tail/cache overhead. Full-model placement,
memory/time and convergence are not established by a tiny smoke.

## Tests and dependencies

Existing environment: Python3.12, PyTorch2.10.0+ROCm7.0, mpi4py4.1.2,
Accelerate1.6.0. The external DEPS above contains Transformers5.27.1,
Matplotlib3.10.8, PyArrow22.0.0 and NumPy1.26.4. No installation runs automatically.

With external TMPDIR, XDG_CACHE_HOME and MPLCONFIGDIR, run
`UPSTREAM_SOAP=<pinned-soap.py> "$PY" -B -m unittest discover -s experiments/convergence_correctness -p test_run.py -v`.
Tests cover independent live hybrid Qwen versus cached output/loss/o_proj dW
at initial and perturbed W, all eight TP SUM gradient slices (CPU collective
substitution), nonconstant attention/MLP gates, active original preconditioners,
token alignment,
persistent Hub refs, completeness/config selection and FP64 retry rejection.
`smoke.py /new/external/inputs` generates a labeled random tiny hybrid model,
local tokenizer and Parquets. Pass those paths to the **same public CLI**;
there is no fixture training path in run.py. This is not pretrained Qwen or
WikiText convergence. The old job6231496 audit remains preserved externally.
