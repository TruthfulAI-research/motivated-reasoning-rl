#!/usr/bin/env bash
# Pod setup for readout_pod.py: the two environments and the model downloads.
#
#   bash setup.sh [nla|olens|all]        (HF_HOME must be set: the folder for the models; podrun's job sets it)
#
# nla    /root/venv-nla   (capture and nla): torch 2.14.1, transformers 5.5.4, peft 0.19.1,
#        flash-linear-attention 0.5.2, EasyNLA at its pinned commit; Qwen3.8-27B, the NLA release, its av_base
# olens  /root/venv-olens (olens): torch 2.9.1, transformers 5.11.0, peft 0.19.1, flash-linear-attention 0.5.1;
#        the lens, its AR and olens.py at the pinned revision, Qwen3.6-27B at the revision olens.py names
# The pins are Adam Karvonen's (the images in modal_app.py and olens_app.py); requirements-<env>.txt is the full
# lock that `uv pip compile` made from requirements-<env>.in. The two can run at the same time as two jobs.
# Idempotent: an environment that is ready is kept, and files already downloaded are not downloaded again.
# The environments and uv's cache are on the container disk: on /workspace, a network volume, writing an
# environment's many small files takes tens of minutes.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
WHAT=${1:-all}
ROOT=${READOUT_ROOT:-/workspace}
: "${HF_HOME:?set HF_HOME to the folder for the model downloads}"
export UV_CACHE_DIR=/root/.uv-cache UV_LINK_MODE=hardlink
command -v uv >/dev/null || { echo "uv is not on PATH: use an image that has it (the steering-vectors pod image)" >&2; exit 1; }
command -v git >/dev/null || { echo "git is not on PATH: EasyNLA is installed from GitHub" >&2; exit 1; }
# Only package versions that are at least 7 days old; the locked versions are older than that.
CUTOFF=$(date -u -d '7 days ago' +%Y-%m-%dT%H:%M:%SZ)
# The same commit as EASYNLA_COMMIT in nla_read.py, which checks the installed one.
EASYNLA="git+https://github.com/adamkarvonen/EasyNLA@53419216e0c38682feb777c8714a12cf01f6b381"

make_env() {
  local name=$1 venv=/root/venv-$1
  if [ ! -e "$venv/.ready" ]; then
    rm -rf "$venv"
    uv venv -q "$venv" --python 3.12
    uv pip install -q --python "$venv/bin/python" --exclude-newer "$CUTOFF" -r "$HERE/requirements-$name.txt"
    if [ "$name" = nla ]; then
      uv pip install -q --python "$venv/bin/python" --exclude-newer "$CUTOFF" --no-deps "$EASYNLA"
    fi
    touch "$venv/.ready"
  fi
  mkdir -p "$ROOT/out/setup"
  uv pip freeze --python "$venv/bin/python" > "$ROOT/out/setup/venv-$name.freeze.txt"
  "$venv/bin/python" -c "
import torch, transformers, peft
assert torch.cuda.is_available(), 'torch does not see a GPU: its CUDA build does not work with this pod'
print('$name:', 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__,
      'GPUs', torch.cuda.device_count())"
  "$venv/bin/python" "$HERE/readout_pod.py" download --tool "$name" --root "$ROOT"
}

case "$WHAT" in
  nla|olens) make_env "$WHAT" ;;
  all) make_env nla; make_env olens ;;
  *) echo "usage: setup.sh [nla|olens|all]" >&2; exit 2 ;;
esac
df -h /root "$HF_HOME" "$ROOT" | sed 's/^/disk: /'
