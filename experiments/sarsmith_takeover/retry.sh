set -eu
h=ai-gpu-a100-b; z=b; d=/mnt/covfout/sarsmith/final1229; name=MolOptAgent-7B
if [[ $1 == v ]];then h=ai-gpu; z=c; d=sar1229; name=DrugAssist;fi
COPYFILE_DISABLE=1 tar czf - experiments/sarsmith_takeover/{fetch_weights,validate_lm}.py | gcloud compute ssh $h --zone us-central1-$z --tunnel-through-iap --command="cd $d && tar xzf - && mkdir retry1 && (nohup env PYTHONPATH=src bash -c 'py=\$HOME/miniconda3/envs/quris/bin/python; \$py -Bu experiments/sarsmith_takeover/fetch_weights.py $name && if test $name = DrugAssist; then \$py -Bu experiments/sarsmith_takeover/validate_lm.py $name; fi' </dev/null >retry1/log 2>&1 & echo \$!)"
