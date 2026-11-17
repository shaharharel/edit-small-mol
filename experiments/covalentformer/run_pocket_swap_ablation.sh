#!/usr/bin/env bash
# Run the mol1 pocket-swap ablation on the A100, with the adapter that produced the 145.
#
# WHICH ADAPTER, AND WHY IT MATTERS. The box carries a second checkout of this repo whose
# sft_runs/ holds chemdfm_pocket_g3g4_int_ext -- ChemDFM-v2.0-14B, arm=pocket, trained on
# sft_out_g3g4_intent_int_ext/sft_pocket.jsonl, best val loss 0.5944. That IS the checkpoint the
# published 145 analogues came from, so this ablation speaks about the model in the paper rather
# than about a replication of it.
#
# WHY IT WAITS. Boltz still owns the GPU for the sec7 cofolds. Two 14B-scale jobs on one 40 GB
# A100 is how you get an OOM three hours in instead of two results.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ZONE=us-central1-a
BOX=ai-gpu-a100
R=/home/shaharh_quris_ai/edit-small-mol/experiments/covalentformer/v6
AD=$R/sft_runs/chemdfm_pocket_g3g4_int_ext/adapter
LOG=data/tier4_scored/sec7_145_progress.log
PY=/opt/miniconda3/envs/quris/bin/python
say() { echo "$(date -u +'%F %H:%M:%S') | [pocketswap] $*" | tee -a "$LOG"; }

say "waiting for the cofolds to release the GPU"
DEADLINE=$(( $(date +%s) + 6*3600 ))
until gcloud compute ssh "$BOX" --zone "$ZONE" --command 'test -f ~/sec7_cofold.done' 2>/dev/null; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "6h deadline waiting for GPU, giving up"; exit 1; }
  sleep 180
done
say "GPU free"

gcloud compute scp experiments/covalentformer/v6/mol1_pocket_swap.jsonl \
  "$BOX":"$R/" --zone "$ZONE" >>data/tier4_scored/sec7_pocketswap.log 2>&1 \
  && say "prompts uploaded" || { say "upload FAILED"; exit 1; }

# The whole run goes into an uploaded script: this box's sshd drops windows under load, and a
# 40-minute generate inside `ssh --command` dies with it.
cat > /tmp/ps_chain.sh <<CHAIN
#!/usr/bin/env bash
set -u
cd $R
PY=/home/shaharh_quris_ai/miniconda3/envs/quris/bin/python
rm -f POCKETSWAP.DONE
\$PY sample_programmes.py --model chemdfm --adapter $AD \
    --prompts mol1_pocket_swap.jsonl --out mol1_pocket_swap_gens.jsonl \
    --n 128 --temperature 0.9 --batch 8 > pocketswap_gen.log 2>&1
echo "exit=\$?" >> pocketswap_gen.log
touch POCKETSWAP.DONE
CHAIN
gcloud compute scp /tmp/ps_chain.sh "$BOX":"$R/" --zone "$ZONE" \
  >>data/tier4_scored/sec7_pocketswap.log 2>&1
gcloud compute ssh "$BOX" --zone "$ZONE" --command \
  "chmod +x $R/ps_chain.sh && cd $R && nohup bash ps_chain.sh > ps_chain.log 2>&1 & echo launched" \
  >>data/tier4_scored/sec7_pocketswap.log 2>&1 \
  && say "generation launched (5 arms x 128 samples)" || { say "launch FAILED"; exit 1; }

say "waiting for POCKETSWAP.DONE"
DEADLINE=$(( $(date +%s) + 8*3600 ))
until gcloud compute ssh "$BOX" --zone "$ZONE" --command "test -f $R/POCKETSWAP.DONE" 2>/dev/null; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "8h deadline, generation did not finish"; exit 1; }
  sleep 180
done

for f in mol1_pocket_swap_gens.jsonl pocketswap_gen.log; do
  gcloud compute scp "$BOX":"$R/$f" experiments/covalentformer/v6/ --zone "$ZONE" \
    >>data/tier4_scored/sec7_pocketswap.log 2>&1 && say "pulled $f" || say "no $f"
done

G=experiments/covalentformer/v6/mol1_pocket_swap_gens.jsonl
[ -s "$G" ] || { say "no generations -- see pocketswap_gen.log"; exit 1; }
$PY -I experiments/covalentformer/v6/score_pocket_swap.py \
    --gens "$G" --out results/paper_evaluation/mol1_pocket_swap.json \
    > data/tier4_scored/sec7_pocketswap_score.log 2>&1 \
  && say "SCORED -> results/paper_evaluation/mol1_pocket_swap.json" \
  || say "scoring FAILED"
# the table itself into the progress log, so the answer is readable without opening anything
sed -n '/^arm /,/^$/p' data/tier4_scored/sec7_pocketswap_score.log | tee -a "$LOG"
grep -E "^Fisher" data/tier4_scored/sec7_pocketswap_score.log | tee -a "$LOG"
say "done"
