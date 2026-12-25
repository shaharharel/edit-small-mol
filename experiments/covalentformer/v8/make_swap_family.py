#!/usr/bin/env python3
"""The hardest specificity control: give M a rationale written for a molecule from a DIFFERENT
chemical family, and see whether it still builds this molecule's analogue.

WHY THE EXISTING CONTROL IS NOT ENOUGH. M_swap_pair hands M a sibling rationale from the SAME paper.
Those siblings share a scaffold and often a series, so a rationale like "add a fluorine to the
para position" can be carried out on the wrong molecule and still land near the right answer. It
scores 1.6%, which already looks decisive, but a sceptic can say the collapse is series-level
bookkeeping rather than molecule-level reading.

WHAT THIS DOES INSTEAD. For each row it picks a donor rationale whose INPUT MOLECULE is maximally
dissimilar to this row's input (Morgan Tanimoto <= --max-tc, default 0.30, and from a different
paper). The instruction is then not merely misassigned, it is chemically inapplicable: it names
groups and positions this scaffold does not have. A model that reads the rationale has nowhere to
go. A model that ignores the rationale and emits a plausible edit of the input scores exactly what
it scored before -- which is what makes this a sharp test rather than a harder version of the same
one.

READ THE RESULT LIKE THIS. Near 0%: M is reading the rationale. Near its oracle score: M is
ignoring the rationale and editing the input, and the oracle number was never about the rationale.
Between: partial. Report alongside echo-the-input, which bounds the "just edit the input" strategy.
"""
import argparse, json, random, sys
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return GEN.GetFingerprint(m) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oracle', required=True, help='M_oracle.jsonl prompts')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-tc', type=float, default=0.30)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    rows = [json.loads(l) for l in open(a.oracle) if l.strip()]
    fps, ok = [], []
    for r in rows:
        f = fp(r.get('input_smiles'))
        fps.append(f)
        ok.append(f is not None)
    print('rows %d | fingerprintable %d' % (len(rows), sum(ok)))

    # The oracle prompt ends with the rationale + '\nSMILES:'; recover the context so a donor
    # sentence can be spliced into the same template rather than a reconstructed one.
    out, stats = [], {'no_fp': 0, 'no_donor': 0, 'suffix_mismatch': 0, 'built': 0}
    tcs = []
    idxs = [i for i in range(len(rows)) if ok[i]]
    for i, r in enumerate(rows):
        sent = r.get('ref_sentence')
        suffix = '%s\nSMILES:' % sent
        if not sent or not r['prompt'].endswith(suffix):
            stats['suffix_mismatch'] += 1
            continue
        ctx = r['prompt'][:-len(suffix)]
        if not ok[i]:
            stats['no_fp'] += 1
            continue
        # sample candidate donors and keep the least similar one that clears the threshold
        cand = random.sample(idxs, min(60, len(idxs)))
        best, best_tc = None, 2.0
        for j in cand:
            if rows[j].get('doc_id') == r.get('doc_id'):
                continue
            tc = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            if tc < best_tc:
                best, best_tc = j, tc
        if best is None or best_tc > a.max_tc:
            stats['no_donor'] += 1
            continue
        d = rows[best]
        tcs.append(best_tc)
        out.append(dict(r, prompt='%s%s\nSMILES:' % (ctx, d['ref_sentence']),
                        rationale_source='swap_family', donor_pair=d.get('pair'),
                        donor_doc_id=d.get('doc_id'), donor_tanimoto=round(best_tc, 4)))
        stats['built'] += 1

    with open(a.out, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    print('wrote %d -> %s' % (len(out), a.out))
    for k, v in stats.items():
        if v:
            print('   %-18s %d' % (k, v))
    if tcs:
        t = np.array(tcs)
        print('   donor Tanimoto: median %.3f  mean %.3f  max %.3f' % (
            np.median(t), t.mean(), t.max()))


if __name__ == '__main__':
    main()
