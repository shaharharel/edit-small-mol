#!/bin/bash
# v9.3 real-weight gate driver, A100-B. One heavy job at a time, sequential.
set -u
cd ~/edit-small-mol
export PYTHONPATH=src
PY=~/miniconda3/envs/quris/bin/python
R=/mnt/bescratch/covf_v93_runs
P=/mnt/bescratch/covf_v93_panels/handwritten_overfit_v1.jsonl
O=/mnt/bescratch/covf_v93_panels/handwritten_onetomany_v1.jsonl

avail=$(df --output=avail -BG /mnt/bescratch | tail -1 | tr -dc '0-9')
echo "=== preflight: /mnt/bescratch ${avail}G avail ==="
if [ "$avail" -lt 20 ]; then echo "ABORT: <20G free"; exit 1; fi

echo "=== r04 overfit M1 ==="
$PY -m covalentformer_model.cli overfit --records $P --run-dir $R/r04_overfit_M1 \
  --tasks M1 --rank 32 --alpha 64 --lr 1e-4 --accum 16 --steps 60 --dropout 0.0 \
  --max-new-tokens 64 --hand-written --save-adapter 2>&1 | grep -vE 'it/s\]|it\]'

echo "=== r05 overfit M3-M ==="
$PY -m covalentformer_model.cli overfit --records $P --run-dir $R/r05_overfit_M3-M \
  --tasks M3-M --rank 32 --alpha 64 --lr 1e-4 --accum 16 --steps 60 --dropout 0.0 \
  --max-new-tokens 64 --hand-written --save-adapter 2>&1 | grep -vE 'it/s\]|it\]'

echo "=== r06 overfit M2 ==="
$PY -m covalentformer_model.cli overfit --records $P --run-dir $R/r06_overfit_M2 \
  --tasks M2 --rank 32 --alpha 64 --lr 1e-4 --accum 16 --steps 60 --dropout 0.0 \
  --max-new-tokens 160 --hand-written --save-adapter 2>&1 | grep -vE 'it/s\]|it\]'

echo "=== r07 overfit M3-R ==="
$PY -m covalentformer_model.cli overfit --records $P --run-dir $R/r07_overfit_M3-R \
  --tasks M3-R --rank 32 --alpha 64 --lr 1e-4 --accum 16 --steps 60 --dropout 0.0 \
  --max-new-tokens 128 --hand-written --save-adapter 2>&1 | grep -vE 'it/s\]|it\]'

echo "=== r08 resume gate, control ==="
$PY -m covalentformer_model.cli resume --records $P --run-dir $R/r08_resume \
  --tasks M1 --rank 32 --alpha 64 --lr 1e-4 --accum 4 --steps 8 2>&1 | grep -vE 'it/s\]|it\]'
echo "=== r08 resume gate, FRESH PROCESS resume ==="
$PY -m covalentformer_model.cli resume --records $P --run-dir $R/r08_resume \
  --tasks M1 --rank 32 --alpha 64 --lr 1e-4 --accum 4 --steps 8 \
  --resume-from $R/r08_resume/ck_step_004 2>&1 | grep -vE 'it/s\]|it\]'
$PY -m covalentformer_model.cli resume-compare --run-dir $R/r08_resume

echo "=== r09 one-to-many, M3-M ==="
$PY -m covalentformer_model.cli onetomany --records $O --run-dir $R/r09_onetomany \
  --tasks M3-M --rank 32 --alpha 64 --lr 1e-4 --accum 8 --steps 30 \
  --k 8 --temperature 1.0 --top-p 0.95 --max-new-tokens 64 2>&1 | grep -vE 'it/s\]|it\]'

echo "=== r10 M3 autonomous chain ==="
$PY -m covalentformer_model.cli infer --records $P --run-dir $R/r10_m3_chain --tasks M3 \
  --rank 32 --alpha 64 --max-new-tokens 160 \
  --adapter-path M3-R=$R/r07_overfit_M3-R/adapter_final M3-M=$R/r05_overfit_M3-M/adapter_final \
  2>&1 | grep -vE 'it/s\]|it\]'

echo "=== ALL GATES DONE ==="
