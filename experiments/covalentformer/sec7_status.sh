#!/usr/bin/env bash
# One command that answers "where is everything?" -- run it any time, it reads live state only.
#
#   bash experiments/covalentformer/sec7_status.sh
#
# Nothing here mutates anything. Every number is read from the box, the state file or the CSVs, so
# it cannot drift from reality the way a hand-maintained progress note does.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE="$ROOT/data/tier4_scored/sec7_145_state.json"
LOG="$ROOT/data/tier4_scored/sec7_145_progress.log"
ZONE=us-central1-a
BOX=ai-gpu-a100

echo "================ sec7 / 145-molecule programme ================"
date -u +"now: %F %H:%M UTC"
echo

echo "--- W1  edit geometry: R-group vs scaffold hop ---"
for f in sec7_edit_geometry.json sec7_training_edit_geometry.json; do
  p="$ROOT/results/paper_evaluation/$f"
  if [ -f "$p" ]; then echo "  [done] $f  ($(date -r "$p" -u +%H:%M) UTC, $(wc -c <"$p") bytes)"
  else echo "  [    ] $f"; fi
done

echo
echo "--- W2  feature computation for the 145 ---"
for f in sec7_145_working.csv sec7_145_full.csv; do
  p="$ROOT/data/tier4_scored/$f"
  if [ -f "$p" ]; then
    echo "  [done] $f  rows=$(( $(wc -l <"$p") - 1 ))  cols=$(head -1 "$p" | awk -F, '{print NF}')"
  else echo "  [    ] $f"; fi
done
[ -f "$STATE" ] && echo "  stages: $(python3 -c "import json;d=json.load(open('$STATE'));print(', '.join('%s=%s'%(k,v if not isinstance(v,dict) else v.get('status','?')) for k,v in d.get('stages',{}).items()))" 2>/dev/null || echo '(unreadable)')"

echo
echo "--- W3  ChEMBL known-SAR retrospective ---"
PY=/opt/miniconda3/envs/quris/bin/python
p="$ROOT/data/tier4_scored/sec7_retrospective_series.json"
if [ -f "$p" ]; then
  echo "  [done] sec7_retrospective_series.json  $($PY -c 'import json,sys,collections
d=json.load(open(sys.argv[1]))["series"]
c=collections.Counter(s["stratum"] for s in d)
print("%d series %s" % (len(d), dict(c)))' "$p" 2>/dev/null)"
else echo "  [    ] sec7_retrospective_series.json"; fi
q="$ROOT/results/paper_evaluation/sec7_retrospective_leakage.json"
if [ -f "$q" ]; then
  echo "  [done] leakage check  $($PY -c 'import json,sys,collections
d=json.load(open(sys.argv[1]))["series"]
print(dict(collections.Counter(s["verdict"] for s in d)))' "$q" 2>/dev/null)"
else echo "  [    ] sec7_retrospective_leakage.json"; fi

echo
echo "--- Boltz cofolds on $BOX (feeds W2 stages 7-8) ---"
st=$(gcloud compute instances describe "$BOX" --zone "$ZONE" --format='value(status)' 2>/dev/null)
echo "  instance: ${st:-unreachable}"
if [ "${st:-}" = "RUNNING" ]; then
  gcloud compute ssh "$BOX" --zone "$ZONE" --command '
    d=$(ls ~/sec7_out/boltz_results_*/predictions/*/*_model_4.cif 2>/dev/null | wc -l)
    echo "  complete (5/5 samples): $d / 176"
    pgrep -f "boltz predict" >/dev/null 2>&1 && echo "  boltz: RUNNING" || echo "  boltz: NOT RUNNING"
    grep -oE "DataLoader 0: +[0-9]+%[^]]*\]" ~/sec7_cofold.log 2>/dev/null | tail -1 | sed "s/^/  /"
    [ -f ~/sec7_cofold.done ] && echo "  >>> ALL_DONE marker present"
  ' 2>/dev/null || echo "  (ssh refused -- sshd flaps under load; the run is unaffected)"
fi

echo
echo "--- recent progress log ---"
[ -f "$LOG" ] && tail -12 "$LOG" || echo "  (none yet)"
echo "==============================================================="
