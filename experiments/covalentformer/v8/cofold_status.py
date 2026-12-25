"""Read-only progress + ETA for the external (lit_v8_3k) cofold run on A and B.

    python experiments/covalentformer/v8/cofold_status.py

Never relaunches anything -- recovery belongs to cofold_watchdog.sh alone, or the two race.

ETA MODEL. Per-length mean seconds measured on the 2,440 jobs of the completed first run, scaled
by the ratio of this run's observed time to that model on the jobs it has already finished (the
ext run is ~12% slower at equal length). MSA fetches add no measurable time (OK vs OK+msa means
agree within 3%), so cached/uncached is ignored. Preemptions are NOT modelled: add a few minutes
per preemption, plus the in-flight job.
"""
import datetime as dt
import re
import subprocess

MACHINES = {'A': '/tmp/ip_A.txt', 'B': '/tmp/ip_B.txt'}
FALLBACK_IP = {'A': '35.188.90.162', 'B': '34.69.173.183'}  # refreshed after the 13 Dec preemption; both change on every restart, /tmp/ip_*.txt wins
MEAN_S = {0: 68, 250: 78, 500: 85, 750: 109, 1000: 140, 1250: 177, 1500: 228}

REMOTE = r'''cd /mnt/covfout; ~/miniconda3/envs/quris/bin/python - <<'EOF'
import json,os,glob
jobs=[json.loads(l) for l in open("cofold_ext.jsonl") if l.strip()]
bad={l.split()[0] for l in open("out/failed.txt") if l.strip()} if os.path.exists("out/failed.txt") else set()
for j in jobs:
    t="%s__%s"%(j["mol_chembl"],j["target_chembl"])
    d=bool(glob.glob("out/boltz_results_%s/**/*.cif"%t,recursive=True))
    print("J",t,j["seq_len"],int(d),int(t in bad))
EOF
echo "R $(ps -eo cmd --no-headers | awk '/cofold_queue/ && !/awk/ {c++} END{print c+0}')"
grep -c "QUEUE COMPLETE" cofold_ext.log | sed 's/^/C /'
grep -E " (OK|FAIL)" cofold_ext.log | sed 's/^/L /'
'''


def model(L):
    return MEAN_S[min(L // 250 * 250, 1500)]


def status(name):
    try:
        ip = open(MACHINES[name]).read().strip()
    except OSError:
        ip = FALLBACK_IP[name]
    r = subprocess.run(['ssh', '-i', '%s/.ssh/google_compute_engine' % __import__('os').environ['HOME'],
                        '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                        '-o', 'StrictHostKeyChecking=no', 'shaharh_quris_ai@' + ip, REMOTE],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0 and not r.stdout:
        return '%s (%s): UNREACHABLE  %s' % (name, ip, r.stderr.strip()[-120:])
    jobs, runners, complete, obs = [], 0, 0, []
    for line in r.stdout.splitlines():
        k, _, rest = line.partition(' ')
        if k == 'J':
            t, L, d, b = rest.split()
            jobs.append((int(L), d == '1', b == '1'))
        elif k == 'R':
            runners = int(rest)
        elif k == 'C':
            complete = int(rest)
        elif k == 'L':
            m = re.search(r' OK\S*\s+(\d+) aa\s+([\d.]+)s', rest)
            if m:
                obs.append((int(m.group(1)), float(m.group(2))))
    rem = [L for L, d, b in jobs if not d and not b]
    done = sum(d for _, d, _ in jobs)
    failed = sum(b for _, d, b in jobs)
    recent = obs[-60:]
    scale = (sum(s for _, s in recent) / sum(model(L) for L, _ in recent)) if recent else 1.12
    hrs = sum(model(L) for L in rem) * scale / 3600
    eta = dt.datetime.now() + dt.timedelta(hours=hrs)
    return ('%s (%s): %d/%d done (%.1f%%), %d failed, %d left | runners=%d%s | speed x%.2f of model '
            '| %.1f h left -> ETA %s'
            % (name, ip, done, len(jobs), 100.0 * done / max(1, len(jobs)), failed, len(rem), runners,
               ' QUEUE COMPLETE' if complete else '', scale, hrs, eta.strftime('%a %d %b %H:%M')))


if __name__ == '__main__':
    print(dt.datetime.now().strftime('%Y-%m-%d %H:%M'))
    for n in MACHINES:
        print(status(n))
