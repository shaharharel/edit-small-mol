#!/usr/bin/env python
"""Take the MSA-server failures back out of the permanent-failure ledger.

On 14 Dec 2026 the ColabFold MSA server started refusing requests at 11:31 on A and
11:32 on B -- the same minute on both machines, so it was the server, not the hosts --
and kept refusing for the rest of the run. 214 of A's 216 failures and 211 of B's 213
carry one of the server's own messages in their stderr tail:

    'Exceeded maximum number of attempts for the MSA generation request.'
    '... persists, please try again an hour later.'

run_cofold_queue.py writes every failure to out/failed.txt and skips those tags on the
next start, which is right for a molecule RDKit cannot embed and wrong for a server that
was down: left alone, these ~425 jobs would never be folded, and they are the uncached
tail of the queue, i.e. precisely the targets whose MSA we do not already have.

The classifier in the runner cannot tell the two apart -- it only checks seq_len >= 1900
to call something 'oom' -- so the evidence has to come from the log's stderr tails, which
is what this reads. A tag is dropped from the ledger only if its stderr tail names the MSA
server AND it has no .cif, so a job that later succeeded on retry is left as it is.

Writes the pruned ledger in place and keeps the original beside it; prints what it did.
Nothing is deleted without a copy.
"""
import argparse
import os
import re
import shutil

MSA_MARKERS = (
    'attempts for the MSA generation request',
    'try again an hour later',
    'MSA generation request',
)


def msa_failed_tags(log_path):
    """Tags whose FAIL line is followed by a stderr tail naming the MSA server."""
    tags, pending = set(), None
    with open(log_path) as fh:
        for line in fh:
            if 'stderr tail:' in line:
                if pending and any(m in line for m in MSA_MARKERS):
                    tags.add(pending)
                pending = None
                continue
            m = re.match(r'\S+\s+(\S+)\s+FAIL\b', line)
            pending = m.group(1) if m else None
    return tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--ledger', required=True)
    ap.add_argument('--out', required=True, help='prediction dir, to check for an existing .cif')
    ap.add_argument('--apply', action='store_true', help='without this, only report')
    a = ap.parse_args()

    msa = msa_failed_tags(a.log)
    kept, dropped = [], []
    with open(a.ledger) as fh:
        for line in fh:
            if not line.strip():
                continue
            tag = line.split()[0]
            has_cif = bool(_find_cif(a.out, tag))
            (dropped if (tag in msa and not has_cif) else kept).append(line.rstrip('\n'))

    print('ledger %d lines | msa-tagged in log %d | dropping %d | keeping %d'
          % (len(kept) + len(dropped), len(msa), len(dropped), len(kept)))
    by_reason = {}
    for l in kept:
        p = l.split()
        by_reason[p[2] if len(p) > 2 else '?'] = by_reason.get(p[2] if len(p) > 2 else '?', 0) + 1
    print('kept by reason: %s' % by_reason)
    if not a.apply:
        print('dry run; pass --apply to rewrite the ledger')
        return
    bak = a.ledger + '.premsaretry'
    if not os.path.exists(bak):
        shutil.copy2(a.ledger, bak)
    with open(a.ledger, 'w') as fh:
        for l in kept:
            fh.write(l + '\n')
    print('rewrote %s (%d lines); original kept at %s' % (a.ledger, len(kept), bak))


def _find_cif(out_dir, tag):
    for root, _dirs, files in os.walk(os.path.join(out_dir, 'boltz_results_%s' % tag)):
        for f in files:
            if f.endswith('.cif'):
                return os.path.join(root, f)
    return None


if __name__ == '__main__':
    main()
