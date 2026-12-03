#!/bin/bash
# Provision on a login node, not inside a compute allocation.
set -euo pipefail

repo=$(realpath "$(dirname "$0")/../..")
root=${1:?Usage: bash experiments/applications/setup.sh /absolute/scratch/application-root [0.6B|8B|both]}
models=${2:-both}
case "$models" in 0.6B|8B|both) ;; *) echo 'Select 0.6B, 8B or both' >&2; exit 1;; esac
test -z "${SLURM_JOB_ID:-}" || { echo 'Run provisioning on the login node' >&2; exit 1; }

# Explicit external storage prevents accidental downloads into Git or home.
root=$("$repo/.venv/bin/python" - "$root" "$repo" <<'PY'
import os, pathlib, sys
root = pathlib.Path(sys.argv[1])
if not root.is_absolute():
    raise SystemExit('Application root must be absolute')
root = root.resolve()
for forbidden in (pathlib.Path.home().resolve(), pathlib.Path(sys.argv[2]).resolve()):
    if root == forbidden or forbidden in root.parents:
        raise SystemExit('Choose scratch storage outside home and the repository')
print(root)
PY
)

mkdir -p "$root" "$root/cache" "$root/tmp" "$root/results"
export HF_HOME="$root/cache/huggingface" XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/tmp" PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false

# Leave room for dependencies before pip; exact missing model bytes are checked below.
"$repo/.venv/bin/python" - "$root" <<'PY'
import shutil, sys
free = shutil.disk_usage(sys.argv[1]).free
print(f'Available filesystem space: {free / 2**30:.1f} GiB', flush=True)
if free < 2 * 2**30:
    raise SystemExit('Need at least 2 GiB free for application dependencies')
PY

if [ ! -e "$root/env" ]; then
    "$repo/.venv/bin/python" -m venv "$root/env"
fi
site=$("$root/env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$repo/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))' > "$site/verified-rocm.pth"

# Constrain Torch to the existing runtime; pip must never replace it with CUDA wheels.
"$repo/.venv/bin/python" -c 'import importlib.metadata as m; print("torch==" + m.version("torch"))' > "$root/torch-constraint.txt"
"$root/env/bin/python" -m pip install -c "$root/torch-constraint.txt" -r "$repo/experiments/applications/requirements.txt"
"$root/env/bin/python" -m pip check
"$root/env/bin/python" -m pip freeze > "$root/requirements-resolved.txt"

"$root/env/bin/python" "$repo/experiments/applications/qwen3.py" provision --root "$root" --models "$models"
