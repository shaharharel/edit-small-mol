#!/bin/bash
set -euo pipefail
name=ai-gpu-a100
if [[ $1 == b ]];then name=$name-b;fi
COPYFILE_DISABLE=1 tar --no-xattrs -czf - src/sarsmith_model/*.py experiments/sarsmith_takeover/{follow.sh,intervention.py} data/covf_v93_panels_historical_safe/{m5h_train_v1,matched_core_train_v2_scoped,train_frac010,train_frac025,train_frac050}__HISTORICAL_SAFE.jsonl data/covf_v93_m5h_pools/m5h_pool_{025,050}__HISTORICAL_SAFE.jsonl data/covf_v93_panels_reasoning_monitor/{reasoning_monitor_v1,reasoning_monitor_v2,TRAIN_DIAGNOSTIC_core_v1}.jsonl | gcloud compute ssh "$name" --zone=us-central1-$1 --tunnel-through-iap --command='cd /mnt/covfout/sarsmith/src && mkdir codex1035 && cd codex1035 && tar xzf - && sha256sum src/sarsmith_model/{trainer,cli,early_stopping}.py'
