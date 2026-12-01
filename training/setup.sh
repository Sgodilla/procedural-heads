#!/bin/bash
# train1 box setup: python pins into the image's venv, the public model at the pinned revision (no token).
set -euo pipefail
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTHONPATH
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
PY=/venv/main/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$PY -c 'import torch; print("torch", torch.__version__, torch.cuda.is_available())'
$PY -m pip install --no-input -q transformers==5.22.1 peft==0.21.2 accelerate==1.15.0 tokenizers==0.23.3 jinja2==3.1.6 huggingface_hub==2.4.0 safetensors==0.8.0 pillow
$PY -c 'import torch, transformers, peft; print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)'
$PY -c 'import sys; from huggingface_hub import snapshot_download as s; print(s("LiquidAI/LFM3-VL-2B", revision="71d8e745d97c224984e0f20412f532a5ce9dfd3e", local_dir="/root/models/lfm3"))'
ls -la /root/models/lfm3 | head -30
echo SETUP_DONE
