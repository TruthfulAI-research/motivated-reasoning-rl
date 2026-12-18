#!/usr/bin/env bash
# Pod setup for 11-layer Oracle Lens replication (Paper Audit & Generalized Pro-Canada).
# Usage: HF_HOME=/root/hf bash pod_setup.sh [nla|olens|all] [--with-ar]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd -P)
WHAT=${1:-all}
WITH_AR=${2:-}
ROOT=${READOUT_ROOT:-/workspace}
: "${HF_HOME:?set HF_HOME to the model download directory (e.g. /root/hf)}"

export UV_CACHE_DIR=/root/.uv-cache
export UV_LINK_MODE=hardlink

command -v uv >/dev/null || { echo "uv not found on PATH" >&2; exit 1; }
MIN_FREE_GB=${MIN_FREE_GB:-180}
AVAIL_GB=$(df -BG --output=avail "$ROOT" | tail -n 1 | tr -dc '0-9')
if [ "${AVAIL_GB:-0}" -lt "$MIN_FREE_GB" ]; then
  echo "ERROR: $ROOT has only ${AVAIL_GB}GB free (< MIN_FREE_GB=${MIN_FREE_GB}GB)" >&2
  exit 1
fi
CUTOFF=$(date -u -d '7 days ago' +%Y-%m-%dT%H:%M:%SZ)

make_env() {
  local name=$1
  local venv=/root/venv-$name
  if [ ! -e "$venv/.ready" ]; then
    rm -rf "$venv"
    uv venv -q "$venv" --python 3.12
    uv pip install -q --python "$venv/bin/python" --exclude-newer "$CUTOFF" -r "$HERE/requirements-$name.txt"
    touch "$venv/.ready"
  fi
  mkdir -p "$ROOT/out/setup"
  uv pip freeze --python "$venv/bin/python" > "$ROOT/out/setup/venv-$name.freeze.txt"
  "$venv/bin/python" -c "
import torch, transformers, peft
assert torch.cuda.is_available(), 'CUDA not available'
print('$name:', 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'GPUs', torch.cuda.device_count())
"
  if [ "$name" = "nla" ]; then
    "$venv/bin/python" "$HERE/pod_capture11.py" download --root "$ROOT"
  else
    if [ "$WITH_AR" = "--with-ar" ]; then
      "$venv/bin/python" "$HERE/pod_olens11.py" download --root "$ROOT" --with-ar
    else
      "$venv/bin/python" "$HERE/pod_olens11.py" download --root "$ROOT"
    fi
  fi
}

case "$WHAT" in
  nla|olens) make_env "$WHAT" ;;
  all) make_env nla; make_env olens ;;
  *) echo "usage: pod_setup.sh [nla|olens|all] [--with-ar]" >&2; exit 2 ;;
esac

df -h /root "$HF_HOME" "$ROOT" | sed 's/^/disk: /'
