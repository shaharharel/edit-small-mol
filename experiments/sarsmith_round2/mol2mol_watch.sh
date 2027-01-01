#!/bin/bash
set -eu
cd ~/Documents/SARsmith/round2/wave1/mol2mol-ft
repo=~/Documents/github/sarsmith-eval
while true; do
  date
  if ! test -e verified-Extended.json || ! test -e verified-12K.json;then
    gcloud compute ssh ai-gpu-a100 --zone us-central1-a --quiet --command='cd /mnt/aigpu/be/wave_1231/m2ft-v1 && tar --ignore-failed-read --exclude="*.pt" --exclude="*.part" -czf - qa-* 12K.log Extended.log 2>/dev/null' >qa.tgz && tar xzf qa.tgz
  fi
  /opt/miniconda3/envs/quris/bin/python -Bu "$repo/experiments/sarsmith_round2/mol2mol_promote.py" "$PWD"
  for arm in 12K Extended;do
    if test -s job-$arm.txt;then
      out=../baselines-validation/Mol2Mol-FT-$arm
      mkdir -p "$out"
      rsync -az --exclude='*.part' harelsh2@slurm-login.lnx.biu.ac.il:/private/chechik-lab/harelsh2/wave_1231/mol2mol-ft-v1/production/$arm/predictions/ "$out/" || true
    fi
  done
  sleep 180
done
