# Qwen3.8 and WikiText snapshots

`download.py` is a standalone Python 3.10+ CLI. It defaults to metadata-only
planning. It discovers every page of the official Qwen model listing, filters
exact owner `Qwen` and prefix `Qwen3.8-`, and verifies live metadata for the six
baseline IDs as well as additional matching releases. It never assumes a named
repository exists. Failed/incomplete discovery, inaccessible repositories,
gated/private repositories, missing weights or missing shards are reported in
JSON and return exit code 2. A successful plan returns 0. A dry-run does not
establish that payload/CDN access works.

## Run from the repository root

Frontier's system Python 3.6 is too old. The existing Python 3.12 environment can
be used read-only. Planning and offline tests use only the standard library;
actual downloads need `huggingface_hub` (already version 0.30.2 in this environment).
Always use `-B` to avoid creating bytecode in the repository.

```bash
PY=/lustre/orion/gen150/scratch/ritvikp/soap-training-qwen3-20261203-v001/env/bin/python

# All official Qwen3.8 models plus WikiText, metadata only:
"$PY" -B experiments/download.py --all

# Only 27B plus WikiText, metadata only:
"$PY" -B experiments/download.py --models Qwen/Qwen3.8-27B --data

# Data only; train, validation and test are always selected:
"$PY" -B experiments/download.py --data
"$PY" -B experiments/download.py --data --config wikitext-2-raw-v1

# Every model's config/tokenizer/custom Python files, no weights or weight indices.
# --all also includes WikiText; omit --all and list --models to exclude data.
"$PY" -B experiments/download.py --all --configs-only
"$PY" -B experiments/download.py --models Qwen/Qwen3.8-27B --configs-only

# External manifest and free-space check, still NO payload download:
"$PY" -B experiments/download.py --all \
  --destination /lustre/orion/gen150/scratch/ritvikp/qwen38-data \
  --manifest /lustre/orion/gen150/scratch/ritvikp/qwen38-plan.json
```

Actual download examples below are deliberately **not** part of verification.
Check the plan and your allocation/quota before running them. The full family is
about 8.02 TB at the metadata revisions observed on 2026-12-25.

```bash
# Explicitly download the complete family and default WikiText config:
"$PY" -B experiments/download.py --all --download \
  --destination /lustre/orion/gen150/scratch/ritvikp/qwen38-data

# Or explicitly download only configs/tokenizers for one model:
"$PY" -B experiments/download.py --models Qwen/Qwen3.8-27B \
  --configs-only --download \
  --destination /lustre/orion/gen150/scratch/ritvikp/qwen38-configs
```

Use `HF_TOKEN` in the environment if access requires authentication. Never put a
token on the command line. Absent `HF_TOKEN`, requests are explicitly anonymous;
saved Hub credentials are not used. Empty/whitespace tokens fail before network
requests. There is no login, token-saving or remote-code execution step. Gated
repositories are conservatively blocked even if an environment token is present;
the plan reports them rather than assuming access has been approved.

If a different environment is needed, create it outside all checkouts:

```bash
ENV=/lustre/orion/gen150/scratch/ritvikp/qwen38-downloader-env
"$PY" -B -m venv "$ENV"
PYTHONDONTWRITEBYTECODE=1 "$ENV/bin/python" -B -m pip install --no-cache-dir \
  -r experiments/requirements.txt
```

## What is selected and validated

- Full model mode selects **every repository file**, including all configs,
  tokenizers, indices, custom code and all weight formats. Selection does not rely
  on conventional shard names or only an index's weight map. In particular,
  27B-FP8's `layers-0.safetensors` through `layers-63.safetensors`,
  `outside.safetensors` and `mtp.safetensors` are all selected.
- Config-only mode uses a config/tokenizer/code allowlist, excludes recognized
  weight extensions and weight indices, and does not fetch or validate weight
  index contents. It uses separate `COMMIT-configs` directories so existing full
  snapshots cannot make a config-only result contain weights.
- WikiText defaults to `Salesforce/wikitext`, config `wikitext-103-raw-v1`.
  Selection includes both numbered train shards plus validation and test
  Parquets. Other config directories work with `--config`. Each split must have
  a complete contiguous shard sequence; no `datasets` package is needed.
- Each model and dataset is resolved to an immutable commit before selection.
  Snapshots use `DESTINATION/models/Qwen--NAME/COMMIT` and
  `DESTINATION/datasets/Salesforce--wikitext/COMMIT`. Different remote revisions
  never share the same snapshot directory. Rerunning the same selection/revision
  lets Hub reuse completed files and resume partial downloads; the CLI resolves
  current metadata again on every invocation. It does not replay old manifests.
- Downloaded files must exist, match metadata size and match the LFS SHA-256 or
  Git blob SHA-1. This reads every selected file, including large weights, once
  more after downloading. Local weight-index references must match the pinned
  metadata index and point to selected files. Index paths are interpreted as
  repository-root paths. Unsupported/malformed metadata fails rather than
  silently relaxing validation.
- JSON includes selection, discovery completion/page count, baseline availability,
  each exact repo/commit/file/size/hash, index references, weight counts, storage
  estimate, errors and per-repo validation status. Dry-run validation is
  `not_downloaded`; only checked downloads become
  `complete_hashes_and_indices_verified`. A download failure leaves an external
  failure manifest and any partial snapshot available for a later resume.

Without `--destination` or `--manifest`, dry-runs only print JSON to stdout. With
`--destination`, the manifest defaults to `DESTINATION/manifest.json` and the
cache to `DESTINATION/.cache`. `--manifest` and `--cache` can override those paths.
All write destinations resolve outside this repository and every enclosing Git
checkout, including symlink aliases. Download mode always requires an explicit
destination. Hub home/cache/Xet paths are set to the external cache before the
optional library import; existing snapshot/cache symlinks are rejected.

Storage estimates sum selected file sizes and disclose unknown sizes. Actual
downloads are blocked if sizes are unknown or filesystem free space is below the
full selected size. This conservative check does not subtract existing/resumable
files. Free space is filesystem-wide, **not user quota**, and excludes extra
temporary/cache overhead. Check site quota separately. Do not run concurrent
invocations into the same destination or manifest. Manifest filenames supplied
by the caller should not overlap payload files.

## Offline verification

All fixtures, manifests and temporary payloads go under an explicitly external
`TMPDIR`; tests make no live network calls and replace Hub transfers with mocks.
They cover discovery/filtering/pagination, extra variants, all 66 nonstandard FP8
weights, unavailable/gated/missing-weight cases, subsets and data configs/splits,
immutable manifests, dry-run isolation, external path safety, storage and
credential failures, repeated resumable snapshot arguments, hashes and indices.

```bash
TEST_TMP=$(mktemp -d /lustre/orion/gen150/scratch/ritvikp/qwen38-tests-XXXXXX)
TMPDIR="$TEST_TMP" "$PY" -B -m unittest discover -s experiments -p test_download.py -v
# Tests clean up their own fixture subdirectories. Remove only this fresh root:
rmdir "$TEST_TMP"
"$PY" -B experiments/download.py --help
```

Live metadata on 2026-12-25 listed six official releases and 772 total weights:
27B=18, 27B-FP8=66, 2.4T-A95B=213, 2.4T-A95B-FP8=213,
Flash-Next=131 and Flash-Next-FP8=131. The supplied expectation had the 131/213
counts reversed between the 2.4T and Flash variants. These observations are not
a hard-coded discovery limit; new matching releases are included dynamically.
