#!/usr/bin/env bash
# PocketPair-Literature v2 cofold driver. Same shape as pp_stereo2_driver.sh, which earned every one
# of its guards on preemptible hardware; only the paths differ. Chunks are walked in queue order,
# and the queue is sorted by pairs-unlocked, so a run cut short is still the most valuable slice.
set -u
export PATH=$HOME/.local/bin:$PATH
ROOT=${COFOLD_ROOT:-$HOME/litv2_cofold/cofold}
OUT=${COFOLD_OUT:-$HOME/litv2_cofold_out}
MSA=${COFOLD_MSA:-$HOME/litv2_msa}
LOG=${COFOLD_LOG:-$HOME/litv2_progress.log}
SHORT=0
mkdir -p "$MSA" "$OUT"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
say "=== PocketPair-Literature v2 cofold start ==="

for c in $(ls -d "$ROOT"/chunk_* 2>/dev/null | sort); do
  cn=$(basename "$c")
  [ -f "$OUT/.$cn.done" ] && continue
  find "$c" -name '._*' -delete 2>/dev/null
  find "$MSA" -name '*.csv' -size -1k -delete 2>/dev/null
  newt=0
  for y in "$c"/*.yaml; do
    [ -f "$y" ] || continue
    # THE PATTERN FOLLOWS $MSA, IT IS NOT HARDCODED. This matched 'lit_msa/' literally, so with
    # any other MSA directory the test never fired, the unresolvable `msa:` line stayed in the
    # yaml, and boltz skipped all 50 jobs of a chunk with "MSA file ... not found" -- a full
    # chunk of silent failures that only the short-chunk guard caught.
    t=$(grep -o "$(basename "$MSA")/[^ ]*\.csv" "$y" | head -1 | sed 's|.*/||; s|\.csv$||')
    if [ -n "$t" ] && [ ! -f "$MSA/$t.csv" ]; then
      sed -i '/msa:/d' "$y"; newt=$((newt+1))
    fi
  done
  if [ -d "$OUT/$cn" ]; then
    had=$(find "$OUT/$cn" -name '*.cif' 2>/dev/null | wc -l)
    rm -rf "$OUT/$cn"
    say "$cn: discarded an incomplete output tree from a preemption ($had cif), restarting clean"
  fi
  n=$(ls "$c"/*.yaml 2>/dev/null | wc -l)
  say "$cn: $n jobs ($newt need a fresh MSA)"

  boltz predict "$c" --use_msa_server --diffusion_samples 1 --no_kernels \
    --output_format mmcif --out_dir "$OUT/$cn" >> "${COFOLD_BOLTZ_LOG:-$HOME/litv2_boltz.log}" 2>&1

  find "$OUT/$cn" -path '*msa*' -name '*.csv' 2>/dev/null | while read -r f; do
    b=$(basename "$f" .csv); b=${b%_0}
    t=${b##*__}
    [ -n "$t" ] && [ ! -f "$MSA/$t.csv" ] && cp "$f" "$MSA/$t.csv"
  done
  cif=$(find "$OUT/$cn" -name '*.cif' 2>/dev/null | wc -l)
  find "$OUT/$cn" -type d -name msa -prune -exec rm -rf {} + 2>/dev/null
  find "$OUT/$cn" -name '*.npz' -delete 2>/dev/null
  # 18-29 GB free at launch and ~4 MB of JSON per prediction: the per-residue pae/pde dumps are
  # the bulk of it and nothing downstream reads them. The contact table comes off the cif and the
  # confidence_*.json, which stay.
  find "$OUT/$cn" -name 'pae_*.json' -o -name 'pde_*.json' -o -name 'plddt_*.json' | xargs -r rm -f

  if [ "$cif" -lt $((n * 3 / 4)) ]; then
    SHORT=$((SHORT + 1))
    say "WARN $cn produced only $cif of $n structures (consecutive short chunks: $SHORT)"
    if [ "$SHORT" -ge 2 ]; then
      say "FATAL two consecutive short chunks -- see ~/lit_boltz.log; stopping"
      exit 1
    fi
  else
    SHORT=0
  fi
  touch "$OUT/.$cn.done"
  say "$cn done: $cif cif | total cif $(find $OUT -name '*.cif' | wc -l) | msa cached $(ls $MSA/*.csv 2>/dev/null | wc -l) | free $(df -h / | awk 'NR==2{print $4}')"
done
say "=== PocketPair-Literature v2 cofold finished ==="
