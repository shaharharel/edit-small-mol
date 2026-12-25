"""Hand the tail of one cofold queue to the machine that has finished its own.

WHY THIS IS NEEDED. The two queues were balanced on length-squared at the start, but A was
preempted thirteen times and B never once, so A fell ~110 jobs behind. B reaches QUEUE COMPLETE
roughly two hours before A and then sits idle, which is both waste and against the standing rule
about idle machines.

WHY IT NEEDS A RESTART ON THE DONOR. The runner loads its queue into memory once at startup, so
truncating the queue file under a running process changes nothing -- A would still work through the
jobs it has already handed away, and the rebalance would save nothing. The donor's runner therefore
has to be restarted against the truncated file. That costs the one job in flight (~70s), which is
far less than the hour the rebalance saves.

The split is by REMAINING WORK, not by job count: the donor keeps the head of its queue (which it is
already working through) and the idle machine takes the tail, so neither touches the same job. Each
machine writes to its own disk, so even an overlap would not corrupt anything -- it would only waste
GPU time, which is the thing being saved.

Usage (dry run first, always):
    python experiments/covalentformer/v8/rebalance_cofold_tail.py \
        --donor-queue results/v8/cofold_run_A.jsonl \
        --donor-done /tmp/dt_A.txt --donor-ledger /tmp/lg_A.txt \
        --give-fraction 0.4
"""
import argparse
import json
import os


def remaining(queue_path, done_path, ledger_path):
    """Jobs still to do: in the queue, no .cif on disk, not in the permanent-failure ledger."""
    jobs = [json.loads(l) for l in open(queue_path) if l.strip()]
    done = set()
    if done_path and os.path.exists(done_path):
        done = {l.strip() for l in open(done_path) if l.strip()}
    bad = set()
    if ledger_path and os.path.exists(ledger_path):
        bad = {l.strip() for l in open(ledger_path) if l.strip()}
    out = []
    for j in jobs:
        tag = '%s__%s' % (j['mol_chembl'], j['target_chembl'])
        if tag not in done and tag not in bad:
            out.append(j)
    return jobs, out


def est_hours(jobs):
    """Measured: ~70s under 500 aa, +0.10 s/aa above. Matches the run's observed times."""
    return sum(70 if j['seq_len'] < 500 else 70 + (j['seq_len'] - 500) * 0.10
               for j in jobs) / 3600.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--donor-queue', required=True)
    ap.add_argument('--donor-done', default=None,
                    help='file of CHEMBLmol__CHEMBLtarget tags the donor has already produced')
    ap.add_argument('--donor-ledger', default=None, help="donor's failed.txt tags")
    ap.add_argument('--give-fraction', type=float, default=0.4,
                    help='share of the donor REMAINING work to hand over (by time, not count)')
    ap.add_argument('--out-keep', default='results/v8/cofold_run_A_keep.jsonl')
    ap.add_argument('--out-give', default='results/v8/cofold_run_A_give.jsonl')
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args()

    allj, rem = remaining(a.donor_queue, a.donor_done, a.donor_ledger)
    if not rem:
        print('  donor has nothing left -- no rebalance needed')
        return

    # the runner sorts (cached-msa first, then longest first); it works the head, so the TAIL is
    # what it reaches last and the safest slice to hand away.
    target = est_hours(rem) * a.give_fraction
    give, acc = [], 0.0
    for j in reversed(rem):
        if acc >= target:
            break
        give.append(j)
        acc += est_hours([j])
    give_tags = {'%s__%s' % (j['mol_chembl'], j['target_chembl']) for j in give}
    keep = [j for j in rem if '%s__%s' % (j['mol_chembl'], j['target_chembl']) not in give_tags]

    print('  donor queue        %d jobs, %d still to do (%.1f h)' % (len(allj), len(rem), est_hours(rem)))
    print('  KEEP on donor      %4d jobs  %.1f h' % (len(keep), est_hours(keep)))
    print('  GIVE to idle box   %4d jobs  %.1f h' % (len(give), est_hours(give)))
    print('  wall clock after   %.1f h  (was %.1f h)' % (max(est_hours(keep), est_hours(give)), est_hours(rem)))

    if not a.execute:
        print('  DRY RUN -- nothing written. Re-run with --execute.')
        return
    for path, sel in ((a.out_keep, keep), (a.out_give, give)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            for j in sel:
                fh.write(json.dumps(j) + '\n')
        print('  wrote %s (%d jobs)' % (path, len(sel)))
    print()
    print('  NEXT: copy the keep file over the donor queue and RESTART its runner (the running')
    print('  process holds the old list in memory), then copy the give file to the idle machine')
    print('  and start a runner there against it.')


if __name__ == '__main__':
    main()
