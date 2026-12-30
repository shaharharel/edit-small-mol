set -e
cd final1229
mkdir check-M5
(nohup bash -c 'exec 9>../codex_gpu.lock; (flock -w 300 9 && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && cd autonomous && PYTHONPATH=src SAR_MODEL=/mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B $HOME/miniconda3/envs/quris/bin/python -Bu experiments/sarsmith_takeover/validate_chem.py M5); echo $? >check-M5/exit' </dev/null >check-M5/log 2>&1 & echo $! >check-M5/pid)
