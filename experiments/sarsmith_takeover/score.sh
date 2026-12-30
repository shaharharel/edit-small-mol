set -euo pipefail
cd /mnt/covfout/sarsmith
exec 9>codex_gpu.lock
flock -n 9
export PYTHONPATH=$PWD/src/cap1fix2-20261228T0130Z
PY=$HOME/miniconda3/envs/quris/bin/python
for task in P-H M3-R; do
 if [[ $task == P-H ]];then d=m5h_lrdecay_20261228T0100Z; v=1;else d=expanded_m3r_20261227T194744Z; v=2;fi
 read ck val < <("$PY" -c 'import json,sys;e=json.load(open(sys.argv[1]));print(e["restore_target"],e["min_observed_value"])' "$d/early_stopping.json")
 out="$PWD/codex_score_0956/$task"
 mkdir "$out"
 "$PY" -u -m sarsmith_model.cli monitor-score --model /mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B --run-dir "$out" --tasks "$task" --arms "$task" --monitor "$PWD/panels/reasoning_monitor_v$v.jsonl" --checkpoints "$ck" --expect "$val" --rank 32 --alpha 64 --dropout 0.05 --dtype bfloat16 --device-map cuda:0 --pocket-mode none --max-len 2048
done
echo DONE
