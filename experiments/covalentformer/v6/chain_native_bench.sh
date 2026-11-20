#!/usr/bin/env bash
# Every generation the M3 diagnosis needs, in one queue so the machine is never idle.
#
#   1. THE NATIVE BENCHMARK. The same 262 pairs re-cut at a 5.0 A table + the 5.0 A residue block
#      -- the form M1, M2 and M3 were trained on. The shipped benchmark is a 4.0 A table with no
#      block, which is g2's training context, so every row for M1/M2/M3/M4 so far has measured a
#      context mismatch as well as model quality. 18.8 residues per prompt now against ~8.
#   2. THE P0 ABLATION, same pairs, no pocket at all. If the prose barely moves, the pocket was
#      decoration -- and that reading only means something once arm and prompt agree, which is
#      why it runs after 1 rather than against the 4 A form.
#   3. THE 10-MOLECULE CHEMIST PANEL. Ten inputs, one per target, k samples each from M1, M2 and
#      M3 at a sampling temperature -- greedy decoding gives one answer per prompt and a chemist
#      comparing methods needs a SET per method, not a point.
#
# Order matters: the native benchmark decides whether M3 is actually weak or merely mis-scored,
# and that answer gates the mixed-corpus arm. So it generates first.
set -u
cd ~/covf_v6 || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate quris
L=~/covf_v6/native_bench.log
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }
M1=~/covf_v6/sft_runs/M1_sp_all/adapter_best
M2=~/covf_v6/sft_runs/M2_sp_potent/adapter_best
M3=~/covf_v6/sft_runs/M3_w4_v15/adapter_best
M4=~/covf_v6/sft_runs/M4_m3_then_m2/adapter_best

gen(){  # tag adapter prompts [extra args]
  [ -d "$2" ] || { say "$1 SKIPPED -- no adapter at $2"; return; }
  [ -f "$3" ] || { say "$1 SKIPPED -- no prompts at $3"; return; }
  python gen_from_prompts.py --model chemdfm --adapter $2 --prompts $3 \
      --out ~/covf_v6/gens_$1.jsonl --max-new 256 --resume ${4:-} >> $L 2>&1 \
    && say "$1 done ($(wc -l < ~/covf_v6/gens_$1.jsonl) rows)" || say "$1 FAILED"
}

say "=== 1. native 262 (5 A table + block) ==="
gen M1_p3 $M1 eval262_P3.jsonl
gen M2_p3 $M2 eval262_P3.jsonl
gen M3_p3 $M3 eval262_P3.jsonl
gen M4_p3 $M4 eval262_P3.jsonl

say "=== 2. P0 ablation (no pocket) ==="
gen M3_p0 $M3 eval262_P0.jsonl
gen M2_p0 $M2 eval262_P0.jsonl

# k samples per prompt. --num-samples alone would still decode greedily and return k identical
# strings, so a temperature and a top_p are passed with it; the seed is fixed so the set is
# reproducible and a chemist's verdict can be traced back to an exact generation.
say "=== 3. 10-molecule panel, 5 samples each, T=0.9 ==="
gen M1_panel10 $M1 panel10_P3.jsonl "--num-samples 5 --temperature 0.9 --top-p 0.95 --seed 11"
gen M2_panel10 $M2 panel10_P3.jsonl "--num-samples 5 --temperature 0.9 --top-p 0.95 --seed 11"
gen M3_panel10 $M3 panel10_P3.jsonl "--num-samples 5 --temperature 0.9 --top-p 0.95 --seed 11"

say "=== all done ==="
touch ~/NATIVE_BENCH.DONE
