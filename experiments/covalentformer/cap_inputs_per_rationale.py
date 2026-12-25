#!/usr/bin/env python
"""Cap how many DISTINCT INPUT MOLECULES share one rationale, for the R (rationale) arm.

THE PROBLEM THIS TARGETS. R's output is almost uninformative about which molecule it describes:
token overlap with its OWN reference rationale is 0.056 against 0.042 with a RANDOM other
reference -- a specificity gap of +0.014, which halves to +0.007 when sampled. Meanwhile one
rationale in the corpus spans up to 50 distinct input molecules, and 82.4% of training rows share
their rationale with another row. Training on that teaches the marginal p(rationale) and not
p(rationale | prompt): if a sentence is correct for 50 different inputs, the cheapest way to fit it
is to ignore the input.

WHY NOT `--reason-weight inv_k` INSTEAD. inv_k scales a row's rationale tokens by 1/k, k = rows
sharing that rationale. That is right for the JOINT model, where the rationale is a side output and
the point is to stop repeated text dominating the gradient while keeping every molecule. For R the
rationale IS the target, and inv_k gives the rationales that appear with the MOST prompts the LEAST
weight -- i.e. it suppresses signal in proportion to how much evidence we have about a mapping.
Capping keeps a few full-weight examples per rationale instead of many starved ones.

WHY NOT CAP ROWS. `--max-per-prompt-reason 3` already caps rows sharing (prompt, rationale) at 3,
and v6cap3 used it. But that caps ANALOGUES PER INPUT, not INPUTS PER RATIONALE, so a series
rationale over 20 inputs x 3 analogues still yields 60 identical sentences. This caps the other
axis, which is the one that destroys mutual information.

WHICH INPUTS ARE KEPT. The most structurally DIVERSE ones, by greedy Morgan-fingerprint
farthest-point selection, not the first N in file order. If a rationale genuinely covers a series,
the retained examples should span it rather than cluster on three near-identical analogues --
otherwise the cap trades duplication for a narrower view of the same chemistry.

    python experiments/covalentformer/cap_inputs_per_rationale.py \
        --in  data/v6_corpus_all/sft_pocket_9k.jsonl \
        --out data/v6_corpus_all/sft_pocket_inputcap3.jsonl --cap 3
"""
from __future__ import annotations

import argparse
import collections
import json

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smi):
    m = Chem.MolFromSmiles(smi or '')
    return GEN.GetFingerprint(m) if m else None


def diverse_pick(smiles, cap):
    """Greedy farthest-point selection over Morgan fingerprints -> up to `cap` spread-out inputs."""
    if len(smiles) <= cap:
        return list(smiles)
    fps = [(s, fp(s)) for s in smiles]
    fps = [(s, f) for s, f in fps if f is not None]
    if len(fps) <= cap:
        return [s for s, _ in fps]
    picked = [fps[0]]
    while len(picked) < cap:
        best, bestd = None, -1.0
        for s, f in fps:
            if any(s == p[0] for p in picked):
                continue
            d = min(1.0 - DataStructs.TanimotoSimilarity(f, p[1]) for p in picked)
            if d > bestd:
                best, bestd = (s, f), d
        if best is None:
            break
        picked.append(best)
    return [s for s, _ in picked]


def reason_of(r):
    return (r.get('completion') or '').split('SMILES:')[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--cap', type=int, default=3)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src)]
    tr = [r for r in rows if r.get('split') == 'train']
    other = [r for r in rows if r.get('split') != 'train']

    # group TRAIN rows by rationale text; the val split is never capped -- it is the yardstick
    byr = collections.defaultdict(list)
    for r in tr:
        byr[reason_of(r)].append(r)

    kept = []
    capped_groups = 0
    for reason, group in byr.items():
        inputs = sorted({r.get('input_smiles') for r in group if r.get('input_smiles')})
        if len(inputs) <= a.cap:
            kept.extend(group)
            continue
        capped_groups += 1
        keep_set = set(diverse_pick(inputs, a.cap))
        kept.extend([r for r in group if r.get('input_smiles') in keep_set])

    out = kept + other
    with open(a.dst, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')

    def stats(ss):
        g = collections.defaultdict(set)
        for r in ss:
            g[reason_of(r)].add(r.get('input_smiles'))
        v = sorted(len(x) for x in g.values())
        return len(g), sum(v) / len(v), v[-1]

    b_n, b_mean, b_max = stats(tr)
    a_n, a_mean, a_max = stats(kept)
    print('train rows      %6d -> %6d (%.0f%% kept)' % (len(tr), len(kept), 100 * len(kept) / len(tr)))
    print('distinct reasons %6d -> %6d' % (b_n, a_n))
    print('inputs/reason    mean %.2f max %3d -> mean %.2f max %3d' % (b_mean, b_max, a_mean, a_max))
    print('groups capped   %6d' % capped_groups)
    print('val/other rows kept unchanged: %d' % len(other))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
