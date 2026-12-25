"""Does longer training improve WITHIN-PAPER specificity, or only paper identification?

Two experts disagree on the one contrast that survived clustering. The ML analysis finds
ck600 -> ck1200 = +0.0162 [+0.0058,+0.0283] under a paper-clustered bootstrap and calls it real.
The metric audit finds that 85.4% of the stride-457 gap is document identification, because the
eval set is block-ordered by paper and stride-457 never lands in the same document.

Both can be true at once: longer training could be getting better at telling papers apart. That
would make a 3-epoch run worthless for the actual goal. So score the same contrast against three
nulls, with the bootstrap clustered on DOCUMENT (56 clusters, not 1,176 rows):

  cross-doc null  -- a reference from a DIFFERENT paper. Rewards paper identification.
  same-doc null   -- a reference from the SAME paper, different row. Paper vocabulary cancels,
                     so only within-paper specificity survives. This is the one that matters.
  random null     -- an exact random permutation, as a check on stride artefacts.
"""
import json
import random
import re
import sys
import collections

TOK = re.compile(r'[a-z]{4,}')


def toks(s):
    return set(TOK.findall((s or '').lower()))


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def reason(r):
    return (r.get('completion') or '').split('SMILES:')[0].strip()


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def gaps(gen, ref, docs, rng):
    """Per-row (own - other) under each null, returned per document for clustered resampling."""
    by_doc = collections.defaultdict(list)
    idx_by_doc = collections.defaultdict(list)
    for i, d in enumerate(docs):
        idx_by_doc[d].append(i)
    n = len(gen)
    perm = list(range(n))
    rng.shuffle(perm)
    for i in range(n):
        g = toks(gen[i])
        own = jac(g, toks(ref[i]))
        sib = [j for j in idx_by_doc[docs[i]] if j != i]
        same = jac(g, toks(ref[rng.choice(sib)])) if sib else None
        pool = [j for j in range(n) if docs[j] != docs[i]]
        cross = jac(g, toks(ref[rng.choice(pool)])) if pool else None
        rnd = jac(g, toks(ref[perm[i]]))
        by_doc[docs[i]].append((own, same, cross, rnd))
    return by_doc


def boot(by_doc, which, iters=4000, seed=1):
    rng = random.Random(seed)
    keys = list(by_doc)
    vals = []
    for _ in range(iters):
        pick = [rng.choice(keys) for _ in keys]        # resample DOCUMENTS, not rows
        xs = [t for k in pick for t in by_doc[k]
              if t[which] is not None]
        if xs:
            vals.append(sum(t[0] - t[which] for t in xs) / len(xs))
    vals.sort()
    pt = sum(t[0] - t[which] for k in by_doc for t in by_doc[k] if t[which] is not None)
    cnt = sum(1 for k in by_doc for t in by_doc[k] if t[which] is not None)
    return pt / cnt, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))], vals


def main(paths):
    ev = load('data/v6_eval/v6_heldout_eval.jsonl')
    ref = [(r.get('ref_reason') or '').strip() for r in ev]
    docs = [str(r.get('doc_id')) for r in ev]
    print('eval: %d rows across %d documents\n' % (len(ev), len(set(docs))))
    store = {}
    print('%-22s %24s %24s %24s' % ('arm', 'cross-doc null', 'random null', 'SAME-DOC null'))
    print('-' * 96)
    for tag, p in paths:
        g = load(p)
        if len(g) < len(ev):
            print('%-22s (only %d rows, skipped)' % (tag, len(g)))
            continue
        gen = [reason(x) for x in g][:len(ev)]
        bd = gaps(gen, ref, docs, random.Random(7))
        store[tag] = bd
        out = []
        for which in (2, 3, 1):
            pt, lo, hi, _ = boot(bd, which)
            out.append('%+.4f [%+.4f,%+.4f]' % (pt, lo, hi))
        print('%-22s %24s %24s %24s' % (tag, out[0], out[1], out[2]))

    if 'ck600' in store and 'ck1200' in store:
        print('\nTHE CONTRAST: ck600 -> ck1200, paired on document')
        rng = random.Random(3)
        for which, name in ((2, 'cross-doc (paper ID)'), (1, 'SAME-DOC (specificity)')):
            keys = [k for k in store['ck1200'] if k in store['ck600']]
            diffs = []
            for _ in range(4000):
                pick = [rng.choice(keys) for _ in keys]
                a = [t for k in pick for t in store['ck1200'][k] if t[which] is not None]
                b = [t for k in pick for t in store['ck600'][k] if t[which] is not None]
                if a and b:
                    diffs.append(sum(t[0] - t[which] for t in a) / len(a)
                                 - sum(t[0] - t[which] for t in b) / len(b))
            diffs.sort()
            pt = sum(diffs) / len(diffs)
            lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]
            p = 2 * min(sum(1 for d in diffs if d <= 0), sum(1 for d in diffs if d >= 0)) / len(diffs)
            print('  %-24s %+.4f [%+.4f,%+.4f]  p=%.3f  %s'
                  % (name, pt, lo, hi, p, 'REAL' if lo > 0 else 'not distinguishable'))


DEFAULT = [('ck600', 'data/v6_results/gens_v6Rcap_ck600.jsonl'),
          ('ck1200', 'data/v6_results/gens_v6Rcap_ck1200.jsonl'),
          ('v6Rbig_ck400', 'data/v6_results/gens_v6Rbig_ck400.jsonl'),
          ('v6Rbig_ck1000', 'data/v6_results/gens_v6Rbig_ck1000.jsonl'),
          ('v6R_ck500', 'data/v6_results/gens_v6R.jsonl'),
          ('v6mix', 'data/v6_results/gens_v6mix.jsonl')]

if __name__ == '__main__':
    # Extra arms may be passed as tag=path on the command line. They are APPENDED to the standing
    # set rather than replacing it, so a new arm is always read next to the incumbents it has to
    # beat -- a lone number on this metric means nothing without v6R_ck500 (+0.0077) beside it.
    extra = [tuple(a.split('=', 1)) for a in sys.argv[1:] if '=' in a]
    main(DEFAULT + extra)
