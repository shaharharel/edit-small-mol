#!/bin/bash
# Fires when the GPU work on machine A finishes: classify v2+v3, funnel the vdW ablation, build
# the ZAP70 chemist task. Waits on the OUTPUT FILE, not on a pgrep pattern -- an earlier queue
# script hung for an hour because its pgrep pattern never stopped matching while the GPU sat idle.
cd "$(dirname "$0")"
P="$(conda info --base)/envs/quris/bin/python"
for i in $(seq 1 240); do
  V3=$(gcloud compute ssh ai-gpu-a100 --zone us-central1-a --command 'wc -l < ~/covf_v6/programme_gens_v3.jsonl 2>/dev/null || echo 0' 2>/dev/null | tr -d ' \r')
  VD=$(gcloud compute ssh ai-gpu-a100 --zone us-central1-a --command 'wc -l < ~/covf_v6/mol1_gens_vdw.jsonl 2>/dev/null || echo 0' 2>/dev/null | tr -d ' \r')
  [ "${V3:-0}" -ge 18 ] && [ "${VD:-0}" -ge 1 ] && break
  sleep 30
done
gcloud compute scp ai-gpu-a100:~/covf_v6/programme_gens_v3.jsonl . --zone us-central1-a 2>/dev/null
gcloud compute scp ai-gpu-a100:~/covf_v6/mol1_gens_vdw.jsonl . --zone us-central1-a 2>/dev/null
echo "=== hit classification on v2+v3 ==="
$P classify_programme_hits.py --gens programme_gens_v2.jsonl programme_gens_v3.jsonl \
   --out programme_hits_classified.json
echo "=== vdW ablation funnel ==="
$P funnel_mol1.py --gens mol1_gens_vdw.jsonl --prompt mol1_prompt_variants_vdw.jsonl \
   --out mol1_funnel_vdw.json
echo CHAIN_DONE
