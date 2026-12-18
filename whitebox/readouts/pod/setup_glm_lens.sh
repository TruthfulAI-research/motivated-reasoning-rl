#!/usr/bin/env bash
# Pod setup for the GLM-5.3-Flash lens engine (glm_lens_*.py): one environment, the subject model and the lens.
#
#   bash setup_glm_lens.sh        (HF_HOME must be set: the folder for the model; podrun's job sets it)
#
# /root/venv-glm-lens: torch 2.15.0, transformers 5.20.2, peft 0.21.2, kernels 0.17.3, flash-linear-attention 0.6.0;
# requirements-glm-lens.txt is the full lock that `uv pip compile` made from requirements-glm-lens.in.
# Downloads: zai-org/GLM-5.3-Flash at the revision the lens was trained on (306 GB; about 8 minutes on the pod of
# 2026-11-30) into HF_HOME, and from agu18dec/mOre-lenses the lens's chat template, its RL adapter iter_000300 and
# its olens.json into /workspace/lensrepo, where glm_lens_engine.py looks for them. Both repositories are public:
# the pod needs no Hugging Face token.
# Idempotent: an environment that was made from this lock file is kept (its .ready file holds the lock's sha256; an
# environment of another lock is made anew), and files already downloaded are not downloaded again. The environment
# and uv's cache are on the container disk, as in setup.sh.
# Stops when the pod's NVIDIA driver is older than 595, the driver this environment's torch was run with
# (`podrun.py up --min-driver 595` finds that before anything is installed).
# The FP8 kernel is not downloaded here: transformers fetches it at the first forward pass, at the commit that
# glm_lens_engine.py pins.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
ROOT=/workspace  # glm_lens_engine.py looks for the lens in /workspace/lensrepo
: "${HF_HOME:?set HF_HOME to the folder for the model download}"
export UV_CACHE_DIR=/root/.uv-cache UV_LINK_MODE=hardlink
command -v uv >/dev/null || { echo "uv is not on PATH: use an image that has it (the steering-vectors pod image)" >&2; exit 1; }
# Only package versions that are at least 7 days old; the locked versions are older than that.
CUTOFF=$(date -u -d '7 days ago' +%Y-%m-%dT%H:%M:%SZ)
VENV=/root/venv-glm-lens
# The same revision as REVISION in glm_lens_engine.py, which loads the model by it.
SUBJECT_REVISION=eb9eb208eb0d988989d07a6a12d0fdeb5f52574a
# agu18dec/mOre-lenses: the pod of 2026-11-30 downloaded the newest revision, which was this one (the repository's
# newest commit then and on 2026-12-01, made on 2026-11-17). The adapter file's sha256 is the one Hugging Face
# lists for it at this revision.
LENS_REVISION=5556f0698f204901ba0387d5ebc80d7963885df0
LENS_RUN=glm-5.3-flash/rl/rl.glm-5.3-flash.ddp600.s1
LENS_ADAPTER_SHA256=e8b93e1db748bcea3dcbded78ade804b81f9c1fb330110acdb3a3ae435d16c88
# iter_000300/adapter_config.json (the lens LoRA's rank, alpha and modules): the sha256 of the copy the run of
# 2026-11-30 kept
LENS_ADAPTER_CONFIG_SHA256=e67a93e9e30098ac55875c6397cbe1ed9947a81751a20c80758bcd57d352159a
MIN_DRIVER=595

mkdir -p "$ROOT/out/setup"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u | head -n 1)
echo "NVIDIA driver: $DRIVER" | tee "$ROOT/out/setup/driver.txt"
case "${DRIVER%%.*}" in
  ''|*[!0-9]*) echo "nvidia-smi reported no driver version" >&2; exit 1 ;;
esac
if [ "${DRIVER%%.*}" -lt "$MIN_DRIVER" ]; then
  echo "the NVIDIA driver is $DRIVER; this environment was run with driver $MIN_DRIVER and is not known to work with an older one" >&2
  exit 1
fi
LOCK_SHA256=$(sha256sum "$HERE/requirements-glm-lens.txt" | cut -d' ' -f1)
if [ "$(cat "$VENV/.ready" 2>/dev/null)" != "$LOCK_SHA256" ]; then
  rm -rf "$VENV"
  uv venv -q "$VENV" --python 3.12
  uv pip install -q --python "$VENV/bin/python" --exclude-newer "$CUTOFF" -r "$HERE/requirements-glm-lens.txt"
  echo "$LOCK_SHA256" > "$VENV/.ready"
fi
uv pip freeze --python "$VENV/bin/python" > "$ROOT/out/setup/venv-glm-lens.freeze.txt"
"$VENV/bin/python" -c "
import torch, transformers, peft
assert torch.cuda.is_available(), 'torch does not see a GPU: its CUDA build does not work with this pod'
print('glm-lens:', 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__,
      'GPUs', torch.cuda.device_count())"
T0=$(date +%s)
"$VENV/bin/hf" download agu18dec/mOre-lenses --revision "$LENS_REVISION" \
    --include "glm-5.3-flash/chat_template.jinja" --include "$LENS_RUN/*" --include "glm-5.3-flash/README.md" \
    --local-dir "$ROOT/lensrepo" > "$ROOT/out/setup/download_lens.log" 2>&1
echo "$LENS_ADAPTER_SHA256  $ROOT/lensrepo/$LENS_RUN/iter_000300/adapter_model.safetensors" | sha256sum -c -
echo "$LENS_ADAPTER_CONFIG_SHA256  $ROOT/lensrepo/$LENS_RUN/iter_000300/adapter_config.json" | sha256sum -c -
"$VENV/bin/hf" download zai-org/GLM-5.3-Flash --revision "$SUBJECT_REVISION" > "$ROOT/out/setup/download_model.log" 2>&1
T1=$(date +%s)
echo "download seconds: $((T1-T0))" | tee "$ROOT/out/setup/download_seconds.txt"
du -sh "$HF_HOME" | tee -a "$ROOT/out/setup/download_seconds.txt"
df -h /root "$HF_HOME" "$ROOT" | sed 's/^/disk: /'
