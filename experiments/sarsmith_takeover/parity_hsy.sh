set -euo pipefail
d=experiments/sarsmith_takeover
b=$HOME/Documents/SARsmith/final/baseline2
export ACCOUNT=ug_chechik BIU_ROOT=/private/chechik-lab/harelsh2/biu-experiments
export SLURM_WORKDIR=$BIU_ROOT/hsy_lines_validation_1230
h=harelsh2@slurm-login.lnx.biu.ac.il
test ! -s "$b/parity.id"
ssh -oBatchMode=yes "$h" "set -e; test \$(df -Pk $BIU_ROOT|awk 'END{print \$4}') -gt 20971520; test \$(squeue -h -u harelsh2 -o %r|grep -vc JobHeldUser || true) -lt 8; mkdir -m 700 $SLURM_WORKDIR"
COPYFILE_DISABLE=1 tar czf - --exclude=__pycache__ src/sarsmith_eval src/sarsmith_model -C "$PWD/$d" ordered.py -C "$b/simple" simple.py validation_inputs.jsonl |ssh -oBatchMode=yes "$h" "cd $SLURM_WORKDIR && tar xzf -"
bash "$HOME/.claude/skills/submit-slurm-biu/slurm.sh" submit "$d/parity_hsy.sbatch" --job-name=s12_hsy_parity |tee "$b/parity.id"
