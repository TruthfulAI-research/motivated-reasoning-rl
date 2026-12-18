#!/usr/bin/env bash
# Pod setup for nla_pod.py: a venv with the versions the loan team's NLA code was tested with, and the two model
# downloads (Qwen3.8-27B; the NLA's av_base + RL adapter + example activations). Idempotent; prints the versions
# when everything is in place. The venv and uv's cache live on the container disk and the models in /dev/shm (RAM):
# /workspace is a network volume, where writing a venv's many small files takes tens of minutes.
set -euo pipefail
cd /root
export HF_HOME=/dev/shm/hf UV_CACHE_DIR=/root/.uv-cache UV_LINK_MODE=hardlink
command -v uv >/dev/null || pip install -q uv
# Package versions at least 7 days old (Johannes's rule); the pins below are older than that.
CUTOFF=$(date -u -d '7 days ago' +%Y-%m-%d)
if [ ! -x /root/venv/bin/python ]; then
  uv venv -q /root/venv --python 3.12
  uv pip install -q --python /root/venv/bin/python --exclude-newer "$CUTOFF" \
    "torch==2.14.1" "transformers==5.19.0" "accelerate==1.15.0" "peft==0.19.1" "flash-linear-attention==0.5.2" \
    safetensors kernels "huggingface_hub[hf_xet]" numpy pyarrow pyyaml
fi
/root/venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("ceselder/qwen3.6-27b-nla-rl",
                  allow_patterns=["av_base/*", "av_rl_adapters/iter_000800/*", "nla_meta.yaml", "data/example_activations.parquet"])
snapshot_download("Qwen/Qwen3.8-27B")
PY
/root/venv/bin/python -c "import torch, transformers, peft, fla; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.device_count())"
