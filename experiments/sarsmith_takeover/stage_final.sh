set -euo pipefail
export COPYFILE_DISABLE=1
s=; if [[ $1 == b ]]; then s=-b; fi
tar -czf - --exclude='__pycache__' src/sarsmith_model src/sarsmith_eval experiments/sarsmith_takeover/production.sh -C "$HOME/Documents/SARsmith/final" production | gcloud compute ssh ai-gpu-a100$s --zone=us-central1-$1 --tunnel-through-iap --command='set -e; cd /mnt/covfout/sarsmith; mkdir -m700 final1229; cd final1229; tar xzf -; cd production; sha256sum -c SHA256SUMS; cd ..; PYTHONPATH=src $HOME/miniconda3/envs/quris/bin/python -B -m sarsmith_model.cli train --help |grep final_rotation; touch STAGED'
