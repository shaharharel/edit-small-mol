"""Only restart confirmed preemptions with outstanding expansion QA work."""
import json
from wave_watch import shell,gcp
from wave_recovery import preempted

def recover_qa(h,out):
    host='ai-gpu-a100'+('-b' if h=='b' else '')
    zone='--zone=us-central1-'+h
    path=out/(h+'.qa-recovery')
    state=json.loads(path.read_text()) if path.exists() else {}
    def save():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state))
        tmp.replace(path)
    vm=json.loads(shell(['gcloud','compute','instances','describe',host,zone,'--format=json']))
    if vm['status']=='TERMINATED':
        if not state.get('needed'):return
        ops=json.loads(shell(['gcloud','compute','operations','list','--filter=operationType=compute.instances.preempted AND targetLink:'+host,'--sort-by=~endTime','--limit=10','--format=json']))
        if not preempted(vm,ops):return
        if state.get('stop')!=vm['lastStopTimestamp']:
            state.update(stop=vm['lastStopTimestamp'],tries=0)
        if state['tries']>=3:raise RuntimeError('QA restart limit '+host)
        state.update(pending=True,tries=state['tries']+1)
        save()
        shell(['gcloud','compute','instances','start',host,zone],timeout=180)
        return
    if vm['status']!='RUNNING':return
    root='/mnt/aigpu/be/wave_1231' if h=='a' else '$HOME/wave_1231'
    names=['qa-03/C1'] if h=='a' else ['qa-03/C2','frozen-17/F1','frozen-17/F4','frozen-17/F5']
    cmd=f'set -e; cd {root};test -d qa-03; for f in {" ".join(names)}; do test -e "$f.exit" || echo "$f";done'
    # The validation transfer owns A6 on GCP only while the BIU copy is held.
    if h=='a':
        cmd+='; test -s c1-audit.exit || echo successors; if test -s flex/A6/owner && ! test -s flex/A6/length-v5/A6/qualification.json; then echo flex/A6;fi'
    else:
        cmd+='; test -s d2-check.exit || echo successors; if test -s qa19.sh && ! test -s dev19-d4a/review.exit;then echo qa19;fi; if test -s calibration/repeat19.sh && ! test -s calibration/repeat19.exit; then echo repeat19;fi'
        for arm in ['D3','D4']:
            d=f'dev19-{arm.lower()}a'
            cmd+=f'; if test -s {d}/dev19.sh && ! test -s {d}/{arm}.exit;then echo {arm};fi'
    if h=='a':
        cmd+='; if test -s donor19.sh && ! test -s A5.donor19.exit;then echo donor19;fi'
        cmd+='; if test -s oracle_extra19/extra19.sh && ! test -s A5.extra19.exit;then echo extra19;fi'
    else:
        cmd+='; if test -s calibration/expand19.sh && ! test -s calibration/expand19.exit;then echo expand19;fi'
    missing=gcp(h,cmd).splitlines()
    if missing and state.get('pending'):
        launch=['set -eu',f'cd {root}','nvidia-smi -L','test -s "$(cat /mnt/covfout/sarsmith/wave_1231/f18858bbb9/output_path)/complete.json"']
        for folder,script in [('frozen-17','frozen_after.sh'),('qa-03','extra_after.sh')]:
            if any(n.startswith(folder+'/') for n in missing):
                launch.append(f'd=$PWD/{folder}; if ! pgrep -f "^bash (.*/)?{script} " >/dev/null;then nohup bash "$d/{script}" "$d" {h} >>"$d/after.log" 2>&1 </dev/null & echo $!;fi')
        for arm in ['D3','D4']:
            if h=='b' and arm in missing:
                d=f'dev19-{arm.lower()}a'
                launch.append(f'(cd {d} && (nohup bash dev19.sh {arm} >>launch.log 2>&1 </dev/null & echo $!))')
        if h=='b' and 'qa19' in missing:
            launch.append('(nohup bash qa19.sh >>qa19.log 2>&1 </dev/null & echo $!)')
        if h=='b' and 'repeat19' in missing:
            launch.append('(nohup bash calibration/repeat19.sh >>calibration/repeat19-launch.log 2>&1 </dev/null & echo $!)')
        for tag,folder,lock in [('donor19','.','donor19'),('extra19','oracle_extra19','extra'),('expand19','calibration','expand19')]:
            if tag in missing:
                launch.append(f'(cd {folder}; nohup flock -n {lock}.lock bash {tag}.sh >>{tag}.launch 2>&1 </dev/null & echo $!)')
        if 'successors' in missing:
            # flex_control is the exclusive launcher for A6. The lock serializes GPU work.
            launch.append(f'if test -s qa_successors.sh;then nohup bash qa_successors.sh {h} >>successors.log 2>&1 </dev/null & echo $!;fi')
        print('QA restart',host,gcp(h,'; '.join(launch)),flush=True)
    state.update(needed=missing,pending=False)
    save()
