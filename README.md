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

For an existing clone, initialize the pinned native-library and reference
submodules before setup (do not use `--remote`, which follows upstream branches):

```bash
git submodule update --init --recursive
```

To include the Qwen3 applications in repository setup, follow
[Applications: Qwen3](#applications-qwen3) after installing this runtime.
On Frontier, put new environments/builds in your writable Orion scratch space
and link them into the checkout; do not fill the home quota. This checkout's
qualified `.venv` and `build/` already point to
`/lustre/orion/gen150/scratch/ritvikp/soap-fresh-start-20261202-v001/{env,native}`;
do not recreate or upgrade them for application setup.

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

## Applications: Qwen3

`experiments/` groups application setup in `experiments/applications/` and
upstream optimizer sources/helpers in `experiments/reference/`. Environments,
models, native installations, caches and results remain in external storage.

`experiments/applications/` provisions the official, unquantized Hugging Face models,
including their configs, generation configs, tokenizers, all safetensors weights,
model cards and licenses. These are **Qwen3**, not Qwen2.5, Base, AWQ or GGUF
substitutes. The official model cards require Transformers >=4.51.0; our
application dependencies pin Transformers 4.51.3 and compatible Hub, tokenizers,
safetensors and Accelerate versions in `experiments/applications/requirements.txt`.

| Selection | Official source | Pinned revision (`experiments/applications/models.json`) |
| --- | --- | --- |
| `0.6B` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `c1899de289a04d12100db370d81485cdf75e47ca` |
| `8B` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `b968826d9c46dd6066d109eabc6255188de91218` |

From the repository root, **on the login node**, select `both` (the default),
`0.6B`, or `8B`. Choose an absolute writable scratch path outside home and Git.
This Frontier path is the prepared instance for `ritvikp`; change it for other
users/sites. Check your project/user quota as well as filesystem capacity;
both model snapshots need about 17 GiB, plus dependencies and temporary space.

```bash
app_root=/lustre/orion/gen150/scratch/$USER/soap-applications-qwen3-20261203-v001
df -h "$(dirname "$app_root")"
lfs quota -u "$USER" /lustre/orion  # Frontier; also check any project quota
taskset -c 0 nice -n 19 bash experiments/applications/setup.sh "$app_root" both
```

For one model only, use `bash experiments/applications/setup.sh "$app_root" 0.6B` or
`bash experiments/applications/setup.sh "$app_root" 8B`. The storage argument is the only
path setting needed: `env/` holds the separate application environment,
`models/Qwen3-{0.6B,8B}/` holds real files (no second weight copy in the Hub
cache), `cache/` holds application caches, `tmp/` holds installation temporaries,
and `results/` holds verification/smoke JSON. No artifacts go into Git or home.
Scratch is purgeable, not archival storage.

Setup borrows `.venv`'s packages read-only through a `.pth` file and installs
application dependencies **only into `app_root/env`**, constraining Torch to the
existing version. It never upgrades `.venv`, rebuilds native libraries, or
touches `experiments/reference/`. Keep the underlying runtime at its current path. The full
resolved package list is saved in `requirements-resolved.txt`. No CUDA wheels,
FlashAttention or native application builds are required.

Re-run the same setup command to resume interrupted Hub downloads or add the
other size. Complete files are reused, not downloaded again. Setup checks free
space before installation and missing model bytes before each download, then
checks every file's size and official SHA-256/Git blob hash, config/tokenizer
loading and chat-template round trip, safetensors headers and complete shard
index coverage. Each model's `provision.json` records the exact origin/revision
and file hashes. To repeat verification **offline**, without installing or
downloading anything (single-core on the login node):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
taskset -c 0 nice -n 19 "$app_root/env/bin/python" experiments/applications/qwen3.py \
    verify --root "$app_root" --models both
```

Only actual model execution belongs on a compute node. After provisioning,
submit the bounded, offline load/forward smoke check from the repository root:

```bash
sbatch --output="$app_root/results/smoke-%j.out" \
       --error="$app_root/results/smoke-%j.err" \
       experiments/applications/check.slurm "$app_root" both
```

The Frontier batch file uses account `gen150`, `develop` QoS, one node/one GPU
rank and a five-minute limit; override account/partition/QoS as needed. It loads
each full model in its official BF16 dtype, checks for missing/unexpected weights,
and performs one short forward with finite logits and loss (seed 42), recording
versions, parameter count and peak GPU allocation in `results/*-smoke.json`.
Other sites can run `env/bin/python experiments/applications/qwen3.py smoke --root ...
--models ...` in their own GPU allocation with their matching Torch runtime.

Verified in the scratch instance above on Frontier MI250X, Python 3.12,
Torch 2.10.0+rocm7.0 and ROCm 7.0.2: job **6064687** completed in **51 seconds**,
exit 0. Both models loaded with no missing/unexpected/mismatched weights and
returned finite `[1, 5, 151936]` logits. Qwen3-0.6B had 596,049,920 unique
parameters, loss 4.36766005 and peak GPU allocation 1,503,803,392 bytes;
Qwen3-8B had 8,190,735,360 parameters, loss 3.68047190 and peak allocation
16,468,822,016 bytes. These are smoke observations, not performance benchmarks.
Logs are `results/smoke-6064687.{out,err}` under `app_root`.

Login-node checks also passed: dependency consistency (`pip check`), model-class
imports, full offline verification of both snapshots, and a complete setup rerun
with all six weight files' sizes, modification times and inodes unchanged.
A temporary same-size config corruption was correctly rejected by its hash;
the real snapshots were not modified. The base environment's package inventory
remained unchanged across the repeat setup. Model storage is about 17 GiB and
the isolated application environment about 631 MiB. No setup blocker remains.

This is **provisioning and inference smoke validation, not training**. No dataset,
training objective, optimizer comparison, TP training integration or performance
campaign is selected. The SOAP optimizer still requires FP32 parameters; the
BF16 inference check does not establish SOAP/Qwen training compatibility.

## Research training: Qwen3 with Megatron

`experiments/training/` is a bounded, pretrained causal-language-model training
harness. It constructs the pinned Canzona submodule's **Megatron-Core
`GPTModel`**, using its local column/row-parallel layers, GQA attention,
vocabulary-parallel cross entropy and Torch RMSNorm. It does not use a
Transformers model for training. Transformers provides tokenization and an
optional independent pretrained-logit smoke oracle only. All upstream submodules
remain unmodified; adapters live in the harness.

The loader preserves Qwen3's explicit 128-wide heads (including 0.6B's query
width of 2048 despite hidden size 1024), grouped QKV packing, per-head Q/K
RMSNorm, SwiGLU gate/up packing, full RoPE with base 1000000, and tied 0.6B
versus untied 8B embeddings/head. Every source tensor and destination parameter
must be accounted for. Nothing is randomly reinitialized or truncated.

**Numerical/optimizer contract:** parameters, forwards, gradients, moments and
SOAP factors use FP32; official BF16 weight values are cast to FP32. No autocast,
BF16 training, CUDA-only fused extensions, Transformer Engine or FlashAttention
are used. The selected matrix optimizer applies to **decoder projection
matrices only**. Every choice uses the same AdamW auxiliary optimizer for
embedding/output weights and norm vectors (same learning rate, betas 0.95/0.95,
epsilon 1e-8 and weight decay). This avoids enormous vocabulary-square factors;
it is not a claim of all-parameter SOAP. SOAP factors cover both full dimensions
of each projection, including 8B's 24576-wide fused FC1; original/Canzona's
upstream factor-size cutoff is explicitly raised. TpRekls retains its different
upstream KL-Shampoo/eigh algorithm; it is not numerically identical SOAP.
FC1's global optimizer matrix is rank-packed `[gate_rank0; up_rank0; ...]`, a
row permutation of HF's `[gate_all; up_all]`; gate/up are not independently
preconditioned. Do not interpret different TP layouts as bitwise-identical runs.

| `--optimizer` | Execution contract |
| --- | --- |
| `original` | Exactly one GPU/rank, TP=1; multi-rank launch rejected before loading |
| `canzona` | Megatron TP; synchronous upstream SOAP (`async_tp=False`), gathered full gradients/state |
| `tp-rekls` | Megatron TP; upstream NVIDIA `TpRekls`, explicit partition dimensions and FP32 highest matmul precision |
| `native` | ROCm/FP32 only; TP=Torch WORLD=MPI WORLD=2, 4 or 8, one visible GPU (device 0) per rank, qualified ELPA/HIP libraries |

World size must equal TP; DP, PP, CP and sequence parallelism are deliberately
unsupported. TP must divide all model dimensions, including eight KV heads.
Q/K norm gradient contributions are **summed** across heads/ranks; already
replicated norm gradients are not summed again. One global clipping norm counts
shards once and replicated parameters once, including auxiliary parameters.
Native SOAP is then called without a second effective clipping pass. SOAP's
first matrix step initializes bases and does not update projection weights;
the common auxiliary AdamW does update on that step.

**Target loss** means mean next-token negative log likelihood, **nats/token**,
over every complete block of the fixed `--eval-data` file. Input is local UTF-8
plain text, tokenized without special tokens or a chat template. Explicit
next-token labels are used; blocks have `--sequence-length` inputs and labels,
no padding, and only the incomplete tail is discarded. Train text cycles in
file order; the evaluation text never changes. Use separate, genuinely held-out
files. The JSON records file SHA-256 hashes, model provenance, block/token counts,
settings, parameter/shard inventory, initial/evaluation losses, optimizer-call
steps, elapsed seconds and `target_loss` or `max_steps`. Initial evaluation can
stop at step zero; otherwise evaluation occurs every `--eval-every` steps and
at the maximum step. Rank-zero stopping is coordinated across TP ranks. For a
quality comparison keep data, tokenizer, sequence length, effective batch,
evaluation cadence and numerical policy fixed. No real dataset or target has
been selected; `fixture-*.txt` are explicitly **smoke fixtures, not results**.

Create a new isolated environment on the **login node**, reusing the provisioned
reference/application/base packages read-only; no dependency download or native
build is necessary. Never rerun setup over an existing environment:

```bash
train_root=/lustre/orion/gen150/scratch/$USER/soap-training-qwen3-20261203-v001
app_root=/lustre/orion/gen150/scratch/$USER/soap-applications-qwen3-20261203-v001
taskset -c 0 nice -n 19 bash experiments/training/setup.sh "$train_root"
```

The two optional setup arguments override the reference environment and
application root. Model/output paths are runtime inputs; keep all large files
outside home/Git. The prepared `ritvikp` training environment uses the paths
above. Launch from the repository root; replace **all** data/target placeholders
with your experiment's choices:

```bash
sbatch --ntasks-per-node=2 --output="$train_root/results/train-%j.out" \
  --error="$train_root/results/train-%j.err" experiments/training/launch.slurm "$train_root" \
  --model 0.6B --models-root "$app_root/models" --optimizer native --tensor-parallel 2 \
  --train-data /absolute/train.txt --eval-data /absolute/held-out.txt \
  --target-loss YOUR_TARGET_NATS --max-steps YOUR_STEP_BOUND \
  --precision fp32 --sequence-length 128 --micro-batch-size 1 --accumulation-steps 1 \
  --eval-every 10 --output "$train_root/results/unique-run-name.json"
```

For original SOAP use `--ntasks-per-node=1 --tensor-parallel 1 --optimizer original`.
For references change the optimizer to `canzona` or `tp-rekls`. Select `--model 8B`
explicitly; there is **no** automatic model reduction, dtype change, backend
substitution or OOM retry. Full-factor 8B and reference gathered states can be
very large; model provisioning/inference does not establish training feasibility.
Override Slurm account, nodes/tasks, QoS and time as needed. The default allocation
is one node/two ranks, ten minutes, develop QoS; this is not a production campaign
launcher. `--help` lists the few optimizer and batching controls. Results require
a fresh output filename; there is no checkpoint/resume or logging platform.

To exercise the full 0.6B model on the labelled fixtures, substitute the two
`experiments/training/fixture-*.txt` paths, `--sequence-length 16 --eval-every 1
--target-loss 0 --max-steps 2 --check-pretrained --check-update`. This checks
initial logits, loss and first/last-layer representative gradients against
independent FP32 HF eager execution, and requires a projection to change after
two real forward/backward/optimizer steps. A large
finite target such as 100 checks the already-met, zero-step stopping path
(omit `--check-update`).

**Completed Frontier checks:** full pretrained Qwen3-0.6B, FP32, sequence length
16, microbatch/accumulation 1, evaluation every step, labelled fixtures. Each row
passed the independent HF logits/loss/representative-gradient oracle and changed
a decoder projection after two real forward/backward/optimizer calls.

| Optimizer | TP | Slurm job | Initial → final fixed-eval NLL | Steps / stop | Harness seconds |
| --- | --- | --- | --- | --- | --- |
| Original | 1 | 6065144 | 5.748265 → 5.579785 | 2 / max_steps | 40.875 |
| Canzona | 2 | 6065256 | 5.748264 → 5.582845 | 2 / target_loss (synthetic 5.65) | 39.771 |
| TpRekls | 2 | 6065192 | 5.748264 → 5.643971 | 2 / max_steps | 124.512 |
| Native | 2 | 6065255 | 5.748264 → 5.573580 | 2 / max_steps | 396.874 |

The target-crossing Canzona run had a four-step bound and both TP ranks exited
at step two. Separate checks passed original target crossing (6065193, step two,
target 5.65) and Canzona TP2 already-met stopping (6065197, step zero, target
100). Across the update runs the maximum initial logit error was 6.13e-5, loss
error 1.44e-6 and representative gradient error 1.59e-4; tolerance assertions
passed. The JSON files and Slurm logs are under the training root's `results/`:
`original-smoke-v3.json`, `canzona-smoke-stop-v4.json`,
`tp-rekls-smoke-v1.json`, `native-smoke-v2.json`, `original-stop-v1.json`,
and `canzona-already-met-v1.json`.

These are **smoke checks, not research quality or performance comparisons**.
Harness elapsed time includes loading, optional HF validation and evaluation;
the native allocation completed in 7m13s. No CUDA-only blocker was encountered
on the explicitly unfused ROCm path. Qwen3-8B training/memory feasibility,
TP4/TP8, multi-node execution, longer sequences, gradient accumulation, and SOAP
QR refresh during full-model training remain **unverified**. BF16 and non-ROCm
training, DP/PP/CP/SP and original multi-GPU execution are unsupported and fail
rather than selecting another algorithm or engine. No real-data campaign has
been launched.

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

## Upstream references

`experiments/reference/` contains three pinned Git submodules. Their initialized
checkouts include the original sources, licenses, documentation and package context:

| Directory | Origin | Exact revision |
| --- | --- | --- |
| `experiments/reference/SOAP` | [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP) | `a1e553530fde97d0e6b307d7c82ac6d38b072340` |
| `experiments/reference/Megatron-Canzona` | [liangyuwang/Megatron-Canzona](https://github.com/liangyuwang/Megatron-Canzona) | `a892689c51f5e6cfce29340e7fc3f5fcaed5672a` |
| `experiments/reference/Emerging-Optimizers` | [NVIDIA-NeMo/Emerging-Optimizers, v0.5.0](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/tree/v0.5.0) | `78d0548380adb01fcb62455dff0586c5b7a4a32e` |

The parent repository tracks three gitlinks, not copies of the upstream files.
`experiments/reference/sources.json` records their canonical URLs, exact revisions
and license paths; Git identifies the source trees at those revisions. Clone
with `--recurse-submodules`, or initialize an existing clone with
`git submodule update --init --recursive`. These commands also preserve the
existing pinned native-library submodules under `third_party/`.

Check the reference gitlinks, checkout revisions, URLs, licenses and clean source
without changing environments or downloading models:

```bash
.venv/bin/python experiments/reference/check_sources.py
```

Reference and training setup run this check before creating an environment;
uninitialized, wrong-pin or dirty sources fail rather than being updated silently.
NVIDIA's versioned `legacy_soap/tp_rekls.py` matches the
[requested documentation source](https://docs.nvidia.com/nemo/emerging-optimizers/0.5.0/_modules/emerging_optimizers/legacy_soap/tp_rekls.html)
after removing Sphinx links and blank lines. Local helpers sit directly under
`experiments/reference/`, outside all three submodules.

From the repository root, prepare a **new** reference environment on the login
node (single-core installation; no experiments there):

```bash
refenv=/lustre/orion/gen150/scratch/$USER/soap-reference-20261203-v001/env
taskset -c 0 nice -n 19 bash experiments/reference/setup.sh "$refenv"
```

That environment is already prepared at the path above for `ritvikp`; do not
rerun setup there. Choose a different, nonexistent path to recreate it.
Existing `reference-sources.pth` and training `.pth` mappings keep the same local
source paths; no environment reinstallation is needed for the submodule conversion.
Setup adds read-only paths to the verified `.venv`'s packages and these source
trees; it installs only small reference dependencies in the new environment,
including NumPy 1.26.4 for Canzona. It never installs into `.venv` or changes
`build/`. It requires the existing Python 3.12/Torch 2.10 ROCm installation to
remain at its current path. No NVIDIA CUDA wheels, Apex, Transformer Engine,
or native Megatron extensions are installed.

Submit the tiny GPU update checks from the repository root:

```bash
sbatch experiments/reference/check.slurm "$refenv"
```

`experiments/reference/check_updates.py` is the runnable example: `soap`, `canzona`, or
`tp_rekls` selects the original optimizer. The batch script runs each with two
GPU ranks using RCCL (PyTorch calls the backend `nccl` on ROCm). Five steps on
small rectangular matrices cover initialization and SOAP QR refreshes; Canzona
and TpRekls additionally exercise row-sharded, column-sharded and replicated
parameters, comparing every update against their full-matrix upstream optimizer.
Checks require changed finite weights, finite state and decreasing quadratic
loss. Canzona uses its synchronous TP executor (`async_tp=False`), ordinary
PyTorch operations and real Megatron process groups, without monkey-patches.
This is an optimizer check, not qualification of full Megatron training,
async scheduling, CUDA graphs or optional NVIDIA fused kernels on AMD.

Verified on Frontier MI250X, Torch 2.10.0+rocm7.0, ROCm module 7.0.2,
seed 42, job **6064047** (58 seconds, exit 0): all three completed five real
steps on both GPU ranks. Quadratic loss started at 472.26943970 and ended at
465.09191895 (SOAP), 465.09391785 (Canzona), and 463.32298279 (TpRekls).
Canzona/TpRekls had **zero** maximum shard error against their full-matrix
counterparts at every step. Logs are in
`/lustre/orion/gen150/scratch/ritvikp/soap-reference-20261203-v001/check-6064047.{out,err}`.
Explicit GPU device binding in the helper resolved an initial final-barrier
stall; no upstream code was changed. There is no remaining blocker for these
optimizer entry points; the untested optional paths above are not claimed runnable.
