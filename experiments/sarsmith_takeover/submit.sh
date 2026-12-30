#!/bin/bash
set -euo pipefail
D=experiments/sarsmith_takeover
export BIU_ROOT=/private/chechik-lab/harelsh2/biu-experiments ACCOUNT=ug_chechik
drv=$HOME/.claude/skills/submit-slurm-biu/slurm.sh
if [[ ! -s $D/snapshot ]]; then
bash "$drv" upload . src/sarsmith_model/*.py "$D/train.sbatch" data/covf_v93_panels_historical_safe/{m5h_train_v1,matched_core_train_v2_scoped,train_frac010,train_frac025,train_frac050}__HISTORICAL_SAFE.jsonl data/covf_v93_m5h_pools/m5h_pool_{025,050}__HISTORICAL_SAFE.jsonl data/covf_v93_panels_reasoning_monitor/{reasoning_monitor_v1,reasoning_monitor_v2,TRAIN_DIAGNOSTIC_core_v1}.jsonl > "$D/snapshot"
fi
export SLURM_WORKDIR="$(cat "$D/snapshot")"
for arm in "$@";do
 mkdir "$D/dispatch-$arm"
 id=$(bash "$drv" submit "$D/train.sbatch" --export=ALL,ARM="$arm" --job-name="sar_$arm")
 echo "$arm $id" | tee -a "$D/jobs"
done
