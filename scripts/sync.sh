#!/usr/bin/env bash
# Push local code to the server copy. Local is the source of truth for code; never edit code on the server.
# No --delete, so parallel contributors never remove each other's files. runs/ (server-only outputs) is excluded.
set -euo pipefail
rsync -az --exclude 'runs/' --exclude '__pycache__/' --exclude '.git/' --exclude '.pytest_cache/' \
  -e "ssh -o BatchMode=yes -o ConnectTimeout=15" \
  /opt/bonsai/dev-tools/statetrace/ tetsing-server:/opt/bonsai/dev-tools/statetrace/
