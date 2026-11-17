#!/usr/bin/env bash
# Everything that happens the moment the Boltz cofolds land.
#
# Two independent things need to happen, one on the GPU and one locally, and the
# ordering below is chosen so the A100 is never idle while still being released as
# early as possible:
#
#   on the box   W3's SFT retrain, started immediately. The adapter that produced the
#                145 mol1 generations no longer exists anywhere -- not on this laptop,
#                not on the A100 (22 adapters there, none trained on this arm), not in
#                GCS -- so W3 cannot prompt the model until the arm is retrained from
#                its surviving training data. Starting it here means the GPU goes
#                straight from Boltz to training with no idle window.
#   locally      the pose metrics, which need only CIF files and a CPU.
#
# The box is stopped by stop_a100_when_idle.sh, which runs whatever happens -- including
# if the retrain crashes -- so a failure cannot leave an A100 billing overnight.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ZONE=us-central1-a
BOX=ai-gpu-a100
DEST=data/boltz_sec7_145
W=data/tier4_scored/sec7_145_working.csv
STATE=data/tier4_scored/sec7_145_state.json
LOG=data/tier4_scored/sec7_145_progress.log
PY=/opt/miniconda3/envs/quris/bin/python
say() { echo "$(date -u +'%F %H:%M:%S') | $*" | tee -a "$LOG"; }

say "post-cofold chain START"

# ---- 1. pull the structures down -------------------------------------------
mkdir -p "$DEST"
if [ ! -f "$DEST/.pulled" ]; then
  say "packing cofolds on the box ..."
  gcloud compute ssh "$BOX" --zone "$ZONE" --command \
    'cd ~ && tar czf sec7_cifs.tgz sec7_out/boltz_results_*/predictions 2>/dev/null; du -sh sec7_cifs.tgz' \
    >>data/tier4_scored/sec7_pull.log 2>&1 || { say "pack FAILED"; }
  say "downloading ..."
  if gcloud compute scp "$BOX":~/sec7_cifs.tgz "$DEST/" --zone "$ZONE" \
       >>data/tier4_scored/sec7_pull.log 2>&1; then
    tar xzf "$DEST/sec7_cifs.tgz" -C "$DEST" \
      && n=$(find "$DEST" -name '*_model_4.cif' | wc -l) \
      && say "extracted, $n molecules with all 5 samples" \
      && touch "$DEST/.pulled"
  else
    say "scp FAILED -- pose stages will be skipped, box still released"
  fi
else
  say "structures already pulled (skip)"
fi

# ---- 2. the GPU is NOT handed to a retrain any more -------------------------
# The retrain existed only because the adapter that produced the 145 was believed lost. It was
# not: it is
#   ~/edit-small-mol/experiments/covalentformer/v6/sft_runs/chemdfm_pocket_g3g4_int_ext/adapter
# on this same box -- a second checkout of this repo that the first search missed, because that
# search covered ~/covf_v6/sft_runs and ~/ckpt_* only. ChemDFM-v2.0-14B, arm=pocket, trained on
# sft_out_g3g4_intent_int_ext/sft_pocket.jsonl (12,392 train / 262 val), best val loss 0.5944,
# correct Qwen pad/eos. So W3 runs on THE checkpoint, not a replication of it, and the
# "different weights" caveat is withdrawn.
#
# What W3 now needs instead is a pocket prompt per series input, which is built by the W3 pocket
# chain and armed separately -- not here, because that chain needs the GPU for cofolds and must
# not race the pose stages for it.
say "W3 retrain intentionally NOT launched (adapter recovered; see comment)"

# ---- 3. pose metrics locally, once per diffusion sample -------------------
if [ -f "$DEST/.pulled" ]; then
  for s in 0 1 2 3 4; do
    out=data/tier4_scored/sec7_145_pose_s$s.csv
    if [ -f "$out" ]; then say "sample $s already done (skip)"; continue; fi
    cp "$W" "$out"
    say "phase3 sample $s ..."
    $PY experiments/rescue_78_phase3.py all \
        --working "$out" --state "$STATE" --log "$LOG" \
        --boltz-dir "$DEST" --sample "$s" \
        >>data/tier4_scored/sec7_stage7_s$s.log 2>&1 \
      && say "sample $s OK" || say "sample $s FAILED (see sec7_stage7_s$s.log)"
  done

  say "aggregating 5 samples ..."
  $PY -I experiments/covalentformer/aggregate_sec7_pose_samples.py \
      >>data/tier4_scored/sec7_aggregate.log 2>&1 \
    && say "aggregate OK" || say "aggregate FAILED"
fi

# ---- 4. schema completion -> sec7_145_full.csv ----------------------------
say "phase4 schema completion ..."
$PY experiments/rescue_78_phase4.py \
    --working "$W" --full data/tier4_scored/sec7_145_full.csv \
    --state "$STATE" --log "$LOG" --cohort-tag covalentformer_sec7 \
    >>data/tier4_scored/sec7_stage10.log 2>&1 \
  && say "phase4 OK" || say "phase4 FAILED"

say "post-cofold chain END (W3 retrain may still be running on the box)"
