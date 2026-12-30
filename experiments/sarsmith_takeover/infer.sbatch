#!/bin/bash
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --time=03:55:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
[[ $(df -Pk .|awk 'END{print $4}') -gt 20971520 ]]
case "$ARM" in
 Qwen3-8B) key=Qwen__Qwen3-8B-b968826; script=lm;;
 MolOptAgent-7B) key=little1d__MolOptAgent-7B-9873d26; script=lm;;
 DrugAssist) key=DrugAssist; script=lm;;
 M0-Y|M0-HSY|M1|M3|M5) key=ChemDFM-v2.0-14B-b3b1d21; script=chem;;
 *) exit 1;;
esac
export SAR_MODEL=/private/chechik-lab/harelsh2/models/$key
test -d "$SAR_MODEL"
if [[ "$script" == lm && -f experiments/sarsmith_takeover/lm_budget.py ]]; then
 export SAR_TOKEN_LIMIT=$("$HOME/envs/sarsmith-v1/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["max_new_tokens"])' "release/$ARM.json")
 exec "$HOME/envs/sarsmith-v1/bin/python" -Bu experiments/sarsmith_takeover/lm_budget.py "$ARM"
fi
exec "$HOME/envs/sarsmith-v1/bin/python" -Bu "experiments/sarsmith_takeover/validate_$script.py" "$ARM"
