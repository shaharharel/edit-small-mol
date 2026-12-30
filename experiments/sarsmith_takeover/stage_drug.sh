set -eu
export PYTHONPATH=src
export SAR_CACHE=$HOME/Documents/SARsmith/final/modelcache
/opt/miniconda3/envs/quris/bin/python -Bu experiments/sarsmith_takeover/fetch_weights.py DrugAssist
dst=/private/chechik-lab/harelsh2/models
host=harelsh2@slurm-login.lnx.biu.ac.il
ssh -oBatchMode=yes "$host" "test ! -e $dst/DrugAssist && mkdir -p $dst/DrugAssist.1229"
rsync -rt --partial -e "ssh -oBatchMode=yes" "$SAR_CACHE/DrugAssist/" "$host:$dst/DrugAssist.1229/"
ssh -oBatchMode=yes "$host" "test ! -e $dst/DrugAssist && mv -T $dst/DrugAssist.1229 $dst/DrugAssist"
