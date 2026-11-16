#!/usr/bin/env bash
# Run a command on the server inside the project dir with the project venv on PATH and GPU 0 selected.
# Usage: scripts/remote.sh 'python -m pytest tests -q'
set -euo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 tetsing-server \
  "cd /opt/bonsai/dev-tools/statetrace && export PATH=/opt/bonsai/dev-tools/.venv/bin:\$PATH CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false && $1" 2>&1 | grep -v 'Permanently added' || true
