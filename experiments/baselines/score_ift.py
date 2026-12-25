"""Score incremental-CLM's samples, using THEIR OWN train/holdout split.

WHAT THEIR PIPELINE EMITS.
  runs/<tag>/config.json   {'data': {'0_<range>_(n)': [[smiles, pActivity], ...],   <- fine-tune
                                     ..., 'holdout': [[smiles, pActivity], ...]}}   <- held out
  runs/<tag>/runs/<rep>/sampled.json
                           {rep: {box: [[smiles, VALID, perplexity, count], ...]}}
  2,048 samples per box per repetition, 5 repetitions -> ~10k samples per paper.

FIELD [1] IS VALIDITY, NOT MEMBERSHIP. I first read it as "already in the training set" and scored
0.0% off the 285 samples where it is False -- which are precisely the 285 that RDKit cannot parse,
while the 9,805 True samples all parse. Verified in their data before fixing: flag=True parses
9805/9805, flag=False parses 0/285. An inverted flag here would have published a 0% against a
method that had actually produced thousands of valid molecules, so the check is kept in the code.

THE METRIC IS THEIRS, NOT A REDEFINITION. Their splitter holds out the MOST POTENT box and
fine-tunes on the rest. The claim in their paper is that the model then designs analogues more
potent than what it was shown. So:
  * HOLDOUT RECOVERY -- did the samples include the potent compounds their splitter withheld?
    This is their own benchmark and the number their paper would quote.
  * AUTHORS-MADE RECOVERY -- did they include any analogue the paper actually made, from our eval
    set, excluding anything in the fine-tuning boxes? This is our metric, so our arms and theirs
    are finally answering the same question.
Compounds in the fine-tuning boxes are excluded from both: reproducing a training molecule is not
a discovery, the same rule that makes our echo-the-input null 0.0%.

BUDGET. They propose ~10k molecules per paper; our arms propose one per eval row. Recovery-at-10k
against recovery-at-1 flatters them, so the budget-matched column keeps only their top-k by the
perplexity THEIR pipeline records, k = the number of proposals our arms got for that paper. Their
method ranks its own output; we do not pick for them. Both columns are reported, always.
"""
import argparse
import collections
import glob
import json
import os

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def canon(s):
    t = (s or '').strip()
    if not t:
        return None
    m = Chem.MolFromSmiles(t)
    if m is None or m.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(m) or None


def load_split(run_dir):
    """Return (train_set, holdout_set) of canonical SMILES from their own config."""
    p = os.path.join(run_dir, 'config.json')
    if not os.path.exists(p):
        return None, None
    try:
        d = json.load(open(p))
    except Exception:
        return None, None
    data = d.get('data') or {}
    train, hold = set(), set()
    for box, rows in data.items():
        tgt = hold if box == 'holdout' else train
        for r in (rows or []):
            c = canon(r[0] if isinstance(r, (list, tuple)) else r)
            if c:
                tgt.add(c)
    return train, hold


def load_samples(run_dir):
    """Pool every repetition; keep each distinct VALID molecule at its best perplexity.

    Returns (best, n_raw, n_invalid, flag_disagreements). flag_disagreements counts rows where
    their VALID flag and RDKit disagree -- expected to be 0, and loudly reported if not, because
    that is the assumption this whole score rests on.
    """
    best, n_raw, n_invalid, dis = {}, 0, 0, 0
    for p in sorted(glob.glob(os.path.join(run_dir, 'runs', '*', 'sampled.json'))):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        for _rep, boxes in (d.items() if isinstance(d, dict) else []):
            if not isinstance(boxes, dict):
                continue
            for _box, rows in boxes.items():
                for r in (rows or []):
                    if not isinstance(r, list) or not r:
                        continue
                    n_raw += 1
                    flag_valid = bool(r[1]) if len(r) > 1 else True
                    perp = float(r[2]) if len(r) > 2 and r[2] is not None else 9e9
                    c = canon(r[0])
                    if (c is not None) != flag_valid:
                        dis += 1
                    if c is None:
                        n_invalid += 1
                        continue
                    if c not in best or perp < best[c]:
                        best[c] = perp
    return best, n_raw, n_invalid, dis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ws', default='data/baselines/ift_ws')
    ap.add_argument('--series-dir', default='data/baselines/ift_series')
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--out', default='results/baselines/ift_recovery.json')
    a = ap.parse_args()

    made = {k: set(v) for k, v in json.load(
        open(os.path.join(a.series_dir, 'authors_made.json'))).items()}
    manifest = {m['doc_id']: m for m in json.load(
        open(os.path.join(a.series_dir, 'manifest.json')))}
    budget = collections.Counter(json.loads(l)['doc_id'] for l in open(a.eval))

    rows, skipped, dis_tot = [], [], 0
    for rd in sorted(glob.glob(os.path.join(a.ws, 'runs', 'doc*'))):
        doc = os.path.basename(rd)[3:]
        train, hold = load_split(rd)
        if train is None:
            skipped.append((doc, 'no config.json'))
            continue
        samples, n_raw, n_invalid, dis = load_samples(rd)
        dis_tot += dis
        if not samples:
            skipped.append((doc, 'no samples yet'))
            continue
        novel = {s: p for s, p in samples.items() if s not in train}
        k = budget.get(doc, 0) or 1
        topk = set(s for s, _ in sorted(novel.items(), key=lambda kv: kv[1])[:k])
        authors = (made.get(doc, set()) - train)
        rows.append({
            'doc_id': doc,
            'n_compounds_in_series': manifest.get(doc, {}).get('n_compounds'),
            'n_raw_samples': n_raw,
            'pct_valid': 100.0 * (n_raw - n_invalid) / max(1, n_raw),
            'n_distinct_novel': len(novel),
            'flag_disagreements': dis,
            'our_budget_k': k,
            'n_holdout': len(hold),
            'holdout_hits_all': len(hold & set(novel)),
            'holdout_hits_topk': len(hold & topk),
            'n_authors_made': len(authors),
            'authors_hits_all': len(authors & set(novel)),
            'authors_hits_topk': len(authors & topk),
        })

    if not rows:
        print('no finished runs with samples yet (%d skipped)' % len(skipped))
        for d, why in skipped[:5]:
            print('  doc%s: %s' % (d, why))
        return

    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    def rate(num, den):
        n = sum(r[num] for r in rows)
        d = sum(r[den] for r in rows)
        return n, d, (100.0 * n / d if d else 0.0)

    ha, hd, hp = rate('holdout_hits_all', 'n_holdout')
    hka, _, hkp = rate('holdout_hits_topk', 'n_holdout')
    aa, ad, ap_ = rate('authors_hits_all', 'n_authors_made')
    aka, _, akp = rate('authors_hits_topk', 'n_authors_made')
    summary = {'papers_scored': len(rows), 'skipped': skipped,
               'flag_disagreements_total': dis_tot,
               'holdout_recovery_all': hp, 'holdout_recovery_topk': hkp,
               'authors_recovery_all': ap_, 'authors_recovery_topk': akp,
               'per_paper': rows}
    json.dump(summary, open(a.out, 'w'), indent=1)

    print('incremental-CLM (Hoermann/Merk, Nat Commun 2026) -- our literature held-out papers')
    print('  papers scored        : %d   (%d not scored: %s)'
          % (len(rows), len(skipped),
             ', '.join('%s=%s' % (d, w) for d, w in skipped[:3]) or '-'))
    print('  valid SMILES         : %.1f%%' % (sum(r['pct_valid'] for r in rows) / len(rows)))
    print('  distinct novel mols  : %.0f per paper (mean), %d total'
          % (sum(r['n_distinct_novel'] for r in rows) / len(rows),
             sum(r['n_distinct_novel'] for r in rows)))
    if dis_tot:
        print('  !! their VALID flag disagreed with RDKit on %d rows -- investigate' % dis_tot)
    print()
    print('  THEIR OWN BENCHMARK -- recover the most-potent box their splitter withheld')
    print('    all samples (~10k/paper) : %d/%d = %.1f%%' % (ha, hd, hp))
    print('    budget-matched (top-k)   : %d/%d = %.1f%%' % (hka, hd, hkp))
    print('  OUR METRIC -- recover an analogue the authors actually made')
    print('    all samples (~10k/paper) : %d/%d = %.1f%%' % (aa, ad, ap_))
    print('    budget-matched (top-k)   : %d/%d = %.1f%%' % (aka, ad, akp))
    print('  wrote %s' % a.out)


if __name__ == '__main__':
    main()
