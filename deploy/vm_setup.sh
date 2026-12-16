#!/usr/bin/env bash
# Runs on the GPU machine once: FFmpeg, uv, the project and a CUDA build of torch.
set -euo pipefail
sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
cd ~/clipforge
uv sync -q
# The lock pins the CPU build for CI; this machine's driver (CUDA 13.0) takes cu130.
uv pip install -q --reinstall "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
uv run --no-sync python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
