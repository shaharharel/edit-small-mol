#!/bin/bash
# Hourly heartbeat: refresh STATUS.md, re-run QA, and RESTART the pipeline if it died.
# Idempotent -- every stage skips work whose output already exists.
cd /Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer
PY=/opt/miniconda3/envs/quris/bin/python
{ echo "--- heartbeat $(date '+%m-%d %H:%M') ---"
  if ! pgrep -f night_pipeline.sh > /dev/null; then
      echo "pipeline NOT running -> relaunching (stages skip completed work)"
      nohup bash stage0/night_pipeline.sh > logs/night_pipeline_outer.log 2>&1 &
  else
      echo "pipeline alive"
  fi
  $PY stage0/qa_sweep.py 2>&1 | tail -8
} >> logs/heartbeat.log 2>&1
