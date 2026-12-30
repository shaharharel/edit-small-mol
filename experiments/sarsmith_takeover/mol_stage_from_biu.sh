set -eu -o pipefail
h=harelsh2@slurm-login.lnx.biu.ac.il
src=/private/chechik-lab/harelsh2/models/little1d__MolOptAgent-7B-9873d26
remote_a(){ gcloud compute ssh ai-gpu-a100 --zone=us-central1-a --tunnel-through-iap --command="$1"; }
dir=/dev/shm/mol-native-1230
remote_a "test \$(df -Pm /dev/shm|awk 'END{print \$4}') -gt 16000 && mkdir -m 700 $dir"
for n in 4 1 2 3;do
 file=model-0000$n-of-00004.safetensors
 for i in 1 2 3;do
   if ssh -oBatchMode=yes "$h" "cd $src && cat $file" | remote_a "cd $dir && cat >$file.partial && mv $file.partial $file"; then break;fi
 done
 remote_a "cd $dir && sha256sum $file"
done
ssh -oBatchMode=yes "$h" "cd $src && tar cf - *.json *.txt *.jinja" |remote_a "cd $dir && tar xf -"
