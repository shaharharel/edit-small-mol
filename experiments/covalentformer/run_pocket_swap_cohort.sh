#!/usr/bin/env bash
# The cohort-scale pocket ablation: 64 held-out targets, 7 arms, 8 samples each.
#
# WHY THIS RUNS AFTER THE mol1 PILOT RATHER THAN INSTEAD OF IT. The pilot (one input, 128 samples)
# answers a different question -- whether the model's PROSE tracks the table it is shown -- with a
# tight interval on one pocket. The claim a reviewer will accept needs the POCKET as the unit of
# analysis, paired across many of them, and needs the MOLECULES to change rather than the
# sentences. Both are cheap; neither substitutes for the other.
#
# The cohort inputs are the 262 held-out val rows of sft_pocket.jsonl, one per target, each with a
# real crystal contact table AND the analogue the chemists actually made -- which is what makes a
# per-arm reference-recovery rate possible at all.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ZONE=us-central1-a
BOX=ai-gpu-a100
R=/home/shaharh_quris_ai/edit-small-mol/experiments/covalentformer/v6
AD=$R/sft_runs/chemdfm_pocket_g3g4_int_ext/adapter
LOG=data/tier4_scored/sec7_145_progress.log
PY=/opt/miniconda3/envs/quris/bin/python
say() { echo "$(date -u +'%F %H:%M:%S') | [pocketcohort] $*" | tee -a "$LOG"; }

# wait for the pilot to finish so the two runs do not share the GPU
say "waiting for the mol1 pilot to finish"
DEADLINE=$(( $(date +%s) + 10*3600 ))
until gcloud compute ssh "$BOX" --zone "$ZONE" --command "test -f $R/POCKETSWAP.DONE" 2>/dev/null; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "10h deadline waiting for the pilot"; exit 1; }
  sleep 180
done
say "pilot done, GPU free"

gcloud compute scp experiments/covalentformer/v6/pocket_swap_cohort.jsonl \
  "$BOX":"$R/" --zone "$ZONE" >>data/tier4_scored/sec7_pocketcohort.log 2>&1 \
  && say "prompts uploaded (448 rows = 64 inputs x 7 arms)" || { say "upload FAILED"; exit 1; }

cat > /tmp/pc_chain.sh <<CHAIN
#!/usr/bin/env bash
set -u
cd $R
PY=/home/shaharh_quris_ai/miniconda3/envs/quris/bin/python
rm -f POCKETCOHORT.DONE
\$PY sample_programmes.py --model chemdfm --adapter $AD \
    --prompts pocket_swap_cohort.jsonl --out pocket_swap_cohort_gens.jsonl \
    --n 8 --temperature 0.9 --batch 8 > pocketcohort_gen.log 2>&1
echo "exit=\$?" >> pocketcohort_gen.log
touch POCKETCOHORT.DONE
CHAIN
gcloud compute scp /tmp/pc_chain.sh "$BOX":"$R/" --zone "$ZONE" \
  >>data/tier4_scored/sec7_pocketcohort.log 2>&1
gcloud compute ssh "$BOX" --zone "$ZONE" --command \
  "chmod +x $R/pc_chain.sh && cd $R && nohup bash pc_chain.sh > pc_chain.log 2>&1 & echo launched" \
  >>data/tier4_scored/sec7_pocketcohort.log 2>&1 \
  && say "generation launched (~3,584 samples)" || { say "launch FAILED"; exit 1; }

say "waiting for POCKETCOHORT.DONE"
DEADLINE=$(( $(date +%s) + 12*3600 ))
until gcloud compute ssh "$BOX" --zone "$ZONE" --command "test -f $R/POCKETCOHORT.DONE" 2>/dev/null; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "12h deadline, generation did not finish"; exit 1; }
  sleep 300
done

for f in pocket_swap_cohort_gens.jsonl pocketcohort_gen.log; do
  gcloud compute scp "$BOX":"$R/$f" experiments/covalentformer/v6/ --zone "$ZONE" \
    >>data/tier4_scored/sec7_pocketcohort.log 2>&1 && say "pulled $f" || say "no $f"
done

G=experiments/covalentformer/v6/pocket_swap_cohort_gens.jsonl
[ -s "$G" ] || { say "no generations -- see pocketcohort_gen.log"; exit 1; }
$PY experiments/covalentformer/v6/score_pocket_swap_cohort.py \
    --gens "$G" --out results/paper_evaluation/pocket_swap_cohort.json \
    > data/tier4_scored/sec7_pocketcohort_score.log 2>&1 \
  && say "SCORED -> results/paper_evaluation/pocket_swap_cohort.json" || say "scoring FAILED"
sed -n '/^arm /,$p' data/tier4_scored/sec7_pocketcohort_score.log | head -24 | tee -a "$LOG"
say "done"
