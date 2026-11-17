#!/usr/bin/env bash
# W3 needs a checkpoint, and the one that produced the 145 mol1 analogues is gone.
#
# WHAT WAS SEARCHED, so nobody repeats it: this laptop (only training data, no weights),
# the A100 (22 adapters under ~/ckpt_* and ~/covf_v6/sft_runs/, none trained on this arm),
# and GCS (gs://ai-temp has no covalentformer checkpoints). The closest surviving adapter is
# `chemdfm_pocket_g3g4` (ChemDFM-14B, best eval_loss 0.604 at epoch 2).
#
# WHY THAT ADAPTER IS NOT USED AS-IS. It is the POCKET arm, and its training data contains
# zero rows with "No pocket structure is provided." -- checked, 0 of 8,917. The ChEMBL series
# in W3 have no measured contact table, so they can only be prompted blind, and prompting a
# pocket-only checkpoint blind is out of distribution. The alternative -- fabricating contact
# tables -- is worse: the model is trained to cite only residues it was shown, so invented
# tables would license invented geometry.
#
# So the blind arm is trained on the same corpus. `sft_blind.jsonl` for
# g3g4_intent_int_ext survives (14,484 rows), and train_sft.py is the published driver, so
# this is the documented recipe re-run, not a new method.
#
# CAVEAT TO CARRY INTO ANY W3 CLAIM: this is a different checkpoint instance from the one
# that generated the 145. Same corpus and recipe, different weights. It is therefore also a
# free replication test of W1 -- if this checkpoint also clips edits at +-6 heavy atoms while
# its corpus goes to 52, W1's "the prompt instruction causes it" holds on fresh weights.
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ZONE=us-central1-a
BOX=ai-gpu-a100
ARM=sft_out_g3g4_intent_int_ext
REMOTE=/home/shaharh_quris_ai/w3

echo "[w3] staging training data + driver onto $BOX"
gcloud compute ssh "$BOX" --zone "$ZONE" --command "mkdir -p $REMOTE/$ARM"
gcloud compute scp "experiments/covalentformer/v6/$ARM/sft_blind.jsonl" \
  "$BOX":"$REMOTE/$ARM/" --zone "$ZONE"
for f in train_sft.py sft_data.py sample_programmes.py; do
  [ -f "experiments/covalentformer/v6/$f" ] && \
    gcloud compute scp "experiments/covalentformer/v6/$f" "$BOX":"$REMOTE/" --zone "$ZONE"
done
gcloud compute scp experiments/covalentformer/v6/retrospective_prompts.jsonl \
  "$BOX":"$REMOTE/" --zone "$ZONE"

# The whole chain goes into one uploaded script: ssh --command on this box dies mid-sequence
# under load, and a chain that must survive one dropped ssh window cannot live in the client.
cat > /tmp/w3_chain.sh <<'CHAIN'
#!/usr/bin/env bash
set -u
cd /home/shaharh_quris_ai/w3
export PYTHONPATH=/home/shaharh_quris_ai/w3:$PYTHONPATH
# NOT /usr/bin/python3 -- that interpreter has no huggingface_hub, peft or trl. The published
# arms were trained in this env, as ~/covf_v6/sft_runs/*/train.log shows.
PY=/home/shaharh_quris_ai/miniconda3/envs/quris/bin/python
say() { echo "$(date -u +'%F %H:%M:%S') | $*"; }
$PY -c 'import torch,peft,trl' || { say "FATAL: training stack missing in $PY"; exit 1; }

say "W3 chain start"
# max_length 2304 matches the surviving pocket_g3g4 config; ChemDFM's tokenizer is not Llama's
# and train_sft refuses to guess, so it is passed explicitly rather than defaulted.
if [ ! -f sft_runs/chemdfm_blind_g3g4_intent_int_ext/adapter/adapter_config.json ]; then
  say "training blind arm (14,484 rows, ~3.5h/epoch)"
  $PY train_sft.py --model chemdfm --arm blind \
      --data-dir sft_out_g3g4_intent_int_ext \
      --out sft_runs/chemdfm_blind_g3g4_intent_int_ext \
      --max-length 2304 --seed 0 > train_blind.log 2>&1
  say "training exit=$?"
else
  say "adapter already present, skipping training"
fi

AD=sft_runs/chemdfm_blind_g3g4_intent_int_ext/adapter
if [ -f "$AD/adapter_config.json" ]; then
  say "generating retrospective analogues (164 prompts x 16 samples)"
  $PY sample_programmes.py --model chemdfm --adapter "$AD" \
      --prompts retrospective_prompts.jsonl \
      --out retrospective_gens.jsonl \
      --n 16 --temperature 0.9 --batch 8 > gen_retro.log 2>&1
  say "generation exit=$?"
else
  say "NO ADAPTER -- training failed, skipping generation"
fi
say "W3 chain done"
touch /home/shaharh_quris_ai/w3/W3_CHAIN.DONE
CHAIN
gcloud compute scp /tmp/w3_chain.sh "$BOX":"$REMOTE/" --zone "$ZONE"
gcloud compute ssh "$BOX" --zone "$ZONE" --command \
  "chmod +x $REMOTE/w3_chain.sh && rm -f $REMOTE/W3_CHAIN.DONE && \
   cd $REMOTE && nohup bash w3_chain.sh > w3_chain.log 2>&1 & echo launched"
echo "[w3] chain launched; marker will be $REMOTE/W3_CHAIN.DONE"
