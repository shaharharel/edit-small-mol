#!/usr/bin/env python
"""Turn the cofold queue into Boltz YAMLs, split across two machines, ordered for early delivery.

    python experiments/covalentformer/w4_make_cofold_jobs.py \
        --queue data/w4_pairs/w4_cofold_queue.csv \
        --seqs data/w4_pairs/w4_target_seqs.json --out-dir data/w4_cofold

ORDER IS A DELIVERABLE, NOT AN IMPLEMENTATION DETAIL. The queue is sorted by pairs-per-cofold, so
the first 337 jobs already carry 10,000 labellable pairs out of 46,704. Boltz given one big
directory offers no ordering guarantee, so jobs are emitted in numbered CHUNKS of 50 and the driver
walks chunks in order. That is what makes partial results usable: after chunk 7 we can hand over a
complete, self-consistent slice rather than a random sample of half-finished targets.

THE SPLIT IS BY TARGET, AND THAT IS THE WHOLE TRICK. An MSA is per PROTEIN, so if both machines held
jobs for the same target they would each compute the same MSA -- and MSA generation, not GPU, is the
binding constraint here: the sec7 run hit ColabFold rate limiting and only escaped it because all
1,000 of its inputs shared one protein. We cannot reuse that trick across 217 targets, so instead
each machine OWNS a disjoint set of targets, computes each of its MSAs exactly once, and reuses it
for every ligand at that target. Targets are dealt alternately by descending pair count so the two
machines get comparable work.

TWO PHASES PER MACHINE.
  phase 1 (seed): one YAML per owned target, run with --use_msa_server. This generates and caches
  that target's MSA. It costs one throwaway structure prediction per target, which is cheaper than
  any separate MSA tooling and needs nothing installed.
  phase 2 (bulk): every remaining job, with `msa:` pointing at the cached CSV, so no further network
  calls happen and the rate limiter is never touched again.

ONE DIFFUSION SAMPLE, DELIBERATELY. sec7 ran 5 and took 4.27 min/item; we need a CONTACT TABLE, not
a confident pose, and the table is read off the single returned structure. A sample of jobs should be
re-run at 5 to confirm the contact list is stable before any claim rests on it.
"""
from __future__ import annotations

import argparse
import json
import os

YAML = """version: 1
sequences:
  - protein:
      id: A
      sequence: {seq}{msa}
  - ligand:
      id: B
      smiles: '{smi}'
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', default='data/w4_pairs/w4_cofold_queue.csv')
    ap.add_argument('--seqs', default='data/w4_pairs/w4_target_seqs.json')
    ap.add_argument('--out-dir', default='data/w4_cofold')
    ap.add_argument('--chunk', type=int, default=50)
    ap.add_argument('--machines', type=int, default=2)
    # PASS AN ABSOLUTE PATH. This string goes verbatim into the YAML's `msa:` line and boltz does
    # not expand shell variables, so a literal $HOME reaches it as a filename and every job whose
    # MSA is already cached dies with FileNotFoundError -- while the jobs whose MSA is MISSING
    # succeed, because the driver strips their msa line. The failure therefore looks like a bad
    # chunk rather than a bad path. It cost a chunk on 2026-11-16.
    ap.add_argument('--msa-dir', default='$HOME/w4_msa',
                    help='path ON THE MACHINE where cached MSAs live')
    ap.add_argument('--chunk-offset', type=int, default=0,
                    help='first chunk number. A supplementary batch must land AFTER the chunks '
                         'already queued, and the driver walks `ls -d chunk_* | sort`, so an '
                         'offset of e.g. 900 appends rather than colliding with chunk_007.')
    ap.add_argument('--owner-from', default=None,
                    help='directory of an EARLIER bundle (with m*/queue.csv). Target ownership is '
                         'copied from it so a supplementary job goes to the machine that already '
                         'holds its MSA; dealing afresh would make the other machine refetch an '
                         'alignment it has no reason to compute twice.')
    a = ap.parse_args()

    import pandas as pd

    q = pd.read_csv(a.queue)
    seqs = json.load(open(a.seqs))

    # deal targets alternately by descending pair count -> balanced, disjoint ownership
    order = (q.groupby('target_chembl_id').n_pairs.sum()
             .sort_values(ascending=False).index.tolist())
    owner = {t: i % a.machines for i, t in enumerate(order)}
    if a.owner_from:
        prior = {}
        for m in range(a.machines):
            f = os.path.join(a.owner_from, 'm%d' % m, 'queue.csv')
            if os.path.exists(f):
                import pandas as _pd
                for t in _pd.read_csv(f).target_chembl_id.unique():
                    prior[t] = m
        kept = sum(1 for t in owner if t in prior)
        owner.update(prior)
        print('ownership: %d of %d targets inherited from %s' % (kept, len(owner), a.owner_from))
    q['machine'] = q.target_chembl_id.map(owner)

    for m in range(a.machines):
        sub = q[q.machine == m].reset_index(drop=True)      # queue order preserved
        root = os.path.join(a.out_dir, 'm%d' % m)
        seed_dir = os.path.join(root, 'seed')
        os.makedirs(seed_dir, exist_ok=True)
        tgts = list(dict.fromkeys(sub.target_chembl_id))

        # phase 1: one seed YAML per owned target (its first, highest-value job)
        for t in tgts:
            r = sub[sub.target_chembl_id == t].iloc[0]
            with open(os.path.join(seed_dir, '%s.yaml' % t), 'w') as fh:
                fh.write(YAML.format(seq=seqs[t]['seq'], msa='', smi=r.anchor_smiles))

        # phase 2: everything, with the cached MSA, in numbered chunks
        n_chunks = 0
        for i in range(0, len(sub), a.chunk):
            cd = os.path.join(root, "chunk_%03d" % (a.chunk_offset + i // a.chunk))
            os.makedirs(cd, exist_ok=True)
            n_chunks += 1
            for _, r in sub.iloc[i:i + a.chunk].iterrows():
                name = '%s__%s' % (r.anchor_id, r.target_chembl_id)
                msa = '\n      msa: %s/%s.csv' % (a.msa_dir, r.target_chembl_id)
                with open(os.path.join(cd, '%s.yaml' % name), 'w') as fh:
                    fh.write(YAML.format(seq=seqs[r.target_chembl_id]['seq'],
                                         msa=msa, smi=r.anchor_smiles))
        sub.to_csv(os.path.join(root, 'queue.csv'), index=False)
        print('machine %d: %d targets, %d jobs, %d pairs, %d chunks'
              % (m, len(tgts), len(sub), sub.n_pairs.sum(), n_chunks))
        cum = sub.n_pairs.cumsum()
        hit = int((cum >= 5000).idxmax()) + 1 if (cum >= 5000).any() else -1
        print('   5,000 pairs on this machine after %d jobs' % hit)
    print('\nwrote %s' % a.out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
