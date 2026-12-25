#!/usr/bin/env bash
# Reset the sec7 cofold batch and relaunch it at 5 diffusion samples over the full 176 inputs.
#
# WHY THIS IS A SCRIPT AND NOT AN SSH ONE-LINER. sshd on that A100 intermittently refuses while
# Boltz is running (13 dataloader workers plus a saturated GPU), and a multi-step `ssh --command`
# that dies halfway leaves the batch in a mixed state -- which already happened once: the 5-sample
# driver was in place but the 176-input archive had never been extracted, so it was quietly
# re-running the old 145 at one sample. Everything that must happen together lives here, so the
# only thing that needs to survive an SSH window is `nohup bash this_script &`.
set -u
cd "$HOME" || exit 1
LOG="$HOME/sec7_reset.log"
exec >>"$LOG" 2>&1
echo "=== reset $(date -u +%F' '%H:%M:%S) ==="

pkill -9 -f run_sec7_cofold_a100 || true
pkill -9 -f 'boltz predict' || true
sleep 6

rm -rf sec7_zap70_144 sec7_out sec7_stage sec7_cofold.log sec7_cofold.done
tar xzf sec7yaml2.tgz || { echo "FATAL: archive missing"; exit 1; }
mv -f sec7_zap70_144/manifest.json "$HOME/sec7_manifest.json"

N=$(ls sec7_zap70_144/*.yaml 2>/dev/null | wc -l)
D=$(ls sec7_zap70_144/decoy_*.yaml 2>/dev/null | wc -l)
S5=$(grep -c 'diffusion_samples 5' run_sec7_cofold_a100.sh)
M4=$(grep -c 'model_4.cif' run_sec7_cofold_a100.sh)
echo "STATE yamls=$N decoys=$D s5=$S5 m4=$M4"
# Refuse to start a run that would produce the wrong thing rather than discovering it in 10 hours.
[ "$N" -eq 176 ] || { echo "FATAL: expected 176 yamls, got $N"; exit 1; }
[ "$D" -eq 31 ]  || { echo "FATAL: expected 31 decoys, got $D"; exit 1; }
[ "$S5" -eq 1 ]  || { echo "FATAL: driver is not at 5 diffusion samples"; exit 1; }
[ "$M4" -eq 1 ]  || { echo "FATAL: driver still tests model_0, not model_4"; exit 1; }

chmod +x run_sec7_cofold_a100.sh
nohup ./run_sec7_cofold_a100.sh > "$HOME/sec7_driver.log" 2>&1 < /dev/null &
echo "LAUNCHED pid=$!"
sleep 40
echo "boltz_procs=$(pgrep -cf 'boltz predict') driver=$(pgrep -cf run_sec7_cofold)"
head -3 "$HOME/sec7_driver.log" 2>/dev/null
echo "RESET_COMPLETE"
