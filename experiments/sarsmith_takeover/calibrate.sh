set -euo pipefail
cd /mnt/covfout/sarsmith
exec 9>codex_gpu.lock
flock -w 1200 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd final1229
base=$PWD
export PYTHONPATH="$PWD/src" SAR_TOKEN_LIMIT=$2
cd "cal-$1-$2"
"$HOME/miniconda3/envs/quris/bin/python" -Bu "$base/experiments/sarsmith_takeover/lm_budget.py" "$1"
