#!/usr/bin/env bash
# W2 stages 2-6: every section-7 column that does NOT need a Boltz pose.
#
# Each stage is an EXISTING cohort driver pointed at our CSV -- nothing here
# recomputes a quantity the repo already knows how to compute. They all enrich
# the CSV in place, so they must run in sequence: two concurrent writers would
# each load the file, add their own columns, and the second save would silently
# drop the first one's work.
#
# Resumable: every stage skips itself if its output column is already present,
# so re-running after a crash costs only the unfinished stage.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
W=data/tier4_scored/sec7_145_working.csv
LOG=data/tier4_scored/sec7_145_progress.log
TMP=$(mktemp -d)
say() { echo "$(date -u +'%F %H:%M:%S') | $*" | tee -a "$LOG"; }
has() { conda run -n quris python -I -c "
import pandas as pd,sys
print('yes' if '$1' in pd.read_csv('$W',nrows=1).columns else 'no')"; }

say "nonpose stages START"

# --- stage 3a  shape overlay vs mol1: shape_Tc_mol1, o3a_score ---------------
if [ "$(has shape_Tc_mol1)" = no ]; then
  say "stage3a shape_tc_vs_mol1 ..."
  conda run -n quris python experiments/shape_tc_vs_mol1.py --csv "$W" --workers 8 \
    >>data/tier4_scored/sec7_stage3a.log 2>&1 && say "stage3a OK" || say "stage3a FAILED"
else say "stage3a skip (present)"; fi

# --- stage 3b  the lenient Murcko SMARTS used by the training reward ---------
# Same SMARTS string as add_murcko_smarts_col.py / murcko_rl_*.toml; that script
# hardcodes its own cohort list, so the pattern is reused rather than the loop.
if [ "$(has mol1_murcko_smarts_match)" = no ]; then
  say "stage3b murcko smarts ..."
  conda run -n quris python -I -c "
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
Q = Chem.MolFromSmarts('O=C(Nc1cncn1)c1cccc2c1CNC2')
d = pd.read_csv('$W', low_memory=False)
d['mol1_murcko_smarts_match'] = [bool(m and m.HasSubstructMatch(Q))
                                 for m in (Chem.MolFromSmiles(str(s)) for s in d['smiles'])]
d.to_csv('$W', index=False)
print('smarts match: %.1f%%' % (100*d['mol1_murcko_smarts_match'].mean()))
" >>data/tier4_scored/sec7_stage3b.log 2>&1 && say "stage3b OK" || say "stage3b FAILED"
else say "stage3b skip (present)"; fi

# --- stage 3c  public-lead panel: max/median/mean/top10 pubTc, closest_lead --
if [ "$(has max_pubTc)" = no ]; then
  say "stage3c pubtc panel v3 ..."
  conda run -n quris python experiments/compute_pubtc_panel_v3.py \
      --input "$W" --output "$TMP/pubtc.csv" --workers 8 \
      >>data/tier4_scored/sec7_stage3c.log 2>&1 \
   && conda run -n quris python -I -c "
import pandas as pd
d = pd.read_csv('$W', low_memory=False); p = pd.read_csv('$TMP/pubtc.csv')
keep = ['row_id','max_pubTc','median_pubTc','mean_pubTc','top10_mean_pubTc','closest_lead']
p = p[[c for c in keep if c in p.columns]]
d = d.merge(p, on='row_id', how='left'); d.to_csv('$W', index=False)
print('pubtc merged, max_pubTc median %.3f' % d['max_pubTc'].median())
" >>data/tier4_scored/sec7_stage3c.log 2>&1 && say "stage3c OK" || say "stage3c FAILED"
else say "stage3c skip (present)"; fi

# --- stage 4b  multi-fingerprint XGB pIC50 -----------------------------------
if [ "$(has pIC50_xgb_multifp)" = no ]; then
  say "stage4b xgb multifp ..."
  conda run -n quris python scripts/score_xgb_multifp_cohort.py \
      --cohort "$W" --in-place \
      >>data/tier4_scored/sec7_stage4b.log 2>&1 && say "stage4b OK" || say "stage4b FAILED"
else say "stage4b skip (present)"; fi

# --- stage 6b  pose-free RDKit strain ----------------------------------------
if [ "$(has rdkit_strain_posefree_kcal_mol)" = no ]; then
  say "stage6b posefree strain ..."
  conda run -n quris python experiments/_stream4_strain_shard.py \
      --input "$W" --output "$TMP/strain.csv" --workers 8 \
      >>data/tier4_scored/sec7_stage6b.log 2>&1 \
   && conda run -n quris python -I -c "
import pandas as pd
d = pd.read_csv('$W', low_memory=False); s = pd.read_csv('$TMP/strain.csv')
col = [c for c in s.columns if 'strain' in c.lower()][0]
s = s[['row_id', col]].rename(columns={col: 'rdkit_strain_posefree_kcal_mol'})
d = d.merge(s, on='row_id', how='left'); d.to_csv('$W', index=False)
print('strain merged, median %.2f' % d['rdkit_strain_posefree_kcal_mol'].median())
" >>data/tier4_scored/sec7_stage6b.log 2>&1 && say "stage6b OK" || say "stage6b FAILED"
else say "stage6b skip (present)"; fi

# --- stage 6a  xTB warhead reactivity (8 cols) -- needs the xtb binary -------
if [ "$(has fukui_plus_Cb)" = no ]; then
  if conda run -n quris which xtb >/dev/null 2>&1; then
    say "stage6a xtb (176 mols) ..."
    conda run -n quris python experiments/xtb_enrich_cohort_csvs.py \
        --csv "$W" --workers 8 \
        >>data/tier4_scored/sec7_stage6a.log 2>&1 && say "stage6a OK" || say "stage6a FAILED"
  else say "stage6a DEFERRED (no xtb binary yet)"; fi
else say "stage6a skip (present)"; fi

say "nonpose stages END"
rm -rf "$TMP"
