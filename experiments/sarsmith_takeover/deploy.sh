#!/bin/bash
set -euo pipefail
host=ai-gpu-a100; cap=1
if [[ $1 == b ]];then host=$host-b; cap=2;fi
COPYFILE_DISABLE=1 tar -czf - src/sarsmith_model/*.py experiments/sarsmith_takeover/gpu.sh | gcloud compute ssh "$host" --zone=us-central1-$1 --tunnel-through-iap --command="cd /mnt/covfout/sarsmith && mkdir src/codex0959 && tar xzf - -C src/codex0959 && (nohup bash src/codex0959/experiments/sarsmith_takeover/gpu.sh reasoning_cap$cap codex_cap${cap}_0959 20261222 >codex_cap$cap.log 2>&1 </dev/null & echo \$!)"
