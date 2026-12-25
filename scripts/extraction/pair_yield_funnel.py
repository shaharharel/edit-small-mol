#!/usr/bin/env python3
"""Account for every merged A+B pair, and price each route that would recover some of them.

WHY. Tranches A and B together produced 16,244 merged pairs and 656 trainable rows -- a 4% yield.
Chasing a third tranche of papers is the obvious move and, on this evidence, the wrong one: the
losses are concentrated in a few named places, and each has a different fix with a different cost.
This script sizes them so the next effort is chosen on numbers instead of on which is easiest.

The four exits, in the order the builder applies them:

  NO STRUCTURE (6,080 pairs, both sides missing). 6,073 are `not_derivable` -- the extractor read
  the paper and said the text does not pin the molecule down. These are R-group table papers: the
  text says "compound 12, R = Me" and the structure lives in a figure or an SI table. Recoverable
  only by parsing those tables, never by re-reading prose.

  HALF A STRUCTURE (2,079 pairs, one side). 886 carry `iupac_name`, meaning one side WAS derivable
  by name. A pair that resolved one side and not the other is usually a compositional label, the
  cheapest structure recovery available and the one `CONTRACT.md` has no route for.

  NO POCKET. A pair needs an A-side accession for the contact table. Where the pair has none but
  its PAPER deposited structures on the same target, that pocket is a surrogate -- weaker evidence,
  and already a flagged field (`pocket_is_surrogate`), so it can be trained as its own arm.
  `paper_accessions` was only ever populated for tranche A, so B's share of this is re-derived here
  from `v2_entry_pmids.json`; without that, B's surrogate pool reads as zero and is simply invisible.

  NO REASONING (5,123 pairs). `observation_only` is not a defect: it is the control arm, pairs where
  the authors reported what happened without saying why. Counted separately because it answers a
  different question -- whether the rationale is doing any work -- rather than adding to the same arm.

Nothing is written. The output is a funnel and a route table.
"""
import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')

REASONING = ('explicit_design_intent', 'post_hoc_explanation')


def pct(n, d):
    return '%5.1f%%' % (100.0 * n / d) if d else '    --'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=os.path.join(PAPERS, 'sarlitAB', 'sarlitA_pairs.json'))
    ap.add_argument('--entry-pmids', default=os.path.join(PAPERS, 'v2_entry_pmids.json'),
                    help='PDB entry -> paper, inverted to give each paper its accessions')
    ap.add_argument('--entry-meta', default=os.path.join(PAPERS, 'v2_entry_meta.json'))
    ap.add_argument('--arm', default=os.path.join(ROOT, 'experiments', 'covalentformer', 'v6',
                                                  'sft_out_sarlitAB', 'sft_pocket.jsonl'),
                    help='the built arm, read for the drop reasons already measured')
    a = ap.parse_args()

    rows = json.load(open(a.pairs))
    N = len(rows)

    # ---- give every paper its accessions, including tranche B's ------------------------------
    by_paper = collections.defaultdict(set)
    for code, v in json.load(open(a.entry_pmids)).items():
        pm = str(v.get('pmid') or '')
        if pm and pm != '-1':
            by_paper[pm].add(code.upper())
    meta = json.load(open(a.entry_meta))
    for r in rows:
        own = set(r.get('paper_accessions') or [])
        r['_paper_acc'] = {c.upper() for c in own} | by_paper.get(str(r['pmid']), set())

    def has(r, s):
        return bool(r.get('smiles_%s' % s))

    struct = {'both': [], 'one': [], 'neither': []}
    for r in rows:
        k = 'both' if (has(r, 'a') and has(r, 'b')) else \
            'neither' if not (has(r, 'a') or has(r, 'b')) else 'one'
        struct[k].append(r)

    print('merged A+B pairs: %d  (A %d, B %d)\n'
          % (N, sum(1 for r in rows if r.get('tranche') == 'A'),
             sum(1 for r in rows if r.get('tranche') != 'A')))

    print('%-46s %7s %7s' % ('FUNNEL', 'pairs', 'of all'))
    for k in ('both', 'one', 'neither'):
        print('%-46s %7d %7s' % ('structures on %s side(s)' % k, len(struct[k]),
                                 pct(len(struct[k]), N)))
    both = struct['both']
    rea = [r for r in both if r.get('reason_type') in REASONING]
    obs = [r for r in both if r.get('reason_type') == 'observation_only']
    print('%-46s %7d %7s' % ('  of which a stated rationale', len(rea), pct(len(rea), N)))
    print('%-46s %7d %7s' % ('  of which observation only', len(obs), pct(len(obs), N)))
    own_pocket = [r for r in rea if r.get('pdb_id_a')]
    print('%-46s %7d %7s' % ('    with an A-side accession', len(own_pocket),
                             pct(len(own_pocket), N)))

    if os.path.exists(a.arm):
        arm = [json.loads(l) for l in open(a.arm)]
        tr = sum(1 for r in arm if r['split'] == 'train')
        drops = collections.Counter(r['reject_reason'] for r in arm if r['split'] == 'excluded')
        print('%-46s %7d %7s' % ('      survived the builder (TRAINED)', tr, pct(tr, N)))
        for k, n in drops.most_common():
            print('%-46s %7d' % ('      dropped: %s' % k[:38], n))

    # ---- route table -------------------------------------------------------------------------
    print('\n%-44s %7s  %s' % ('RECOVERY ROUTE', 'pairs', 'what it needs'))

    r1 = [r for r in obs if r.get('pdb_id_a')]
    print('%-44s %7d  %s' % ('1 observation-only control arm', len(r1),
                             'nothing new -- build_sarlita_arm.py --reason-mode observation_only'))

    r2 = [r for r in rea if not r.get('pdb_id_a') and r['_paper_acc']]
    r2b = [r for r in obs if not r.get('pdb_id_a') and r['_paper_acc']]
    print('%-44s %7d  %s' % ('2 surrogate pocket from paper accession', len(r2),
                             'pick a same-target entry; flag pocket_is_surrogate'))
    print('%-44s %7d  %s' % ('   (same route, observation-only)', len(r2b), ''))

    # Route 3 is the drop pile the builder already measured: the pair HAS an accession, the pocket
    # is real, and compound A is simply not the deposited ligand in it.
    r3 = drops.get("A's chemical component not identifiable", 0) if os.path.exists(a.arm) else 0
    print('%-44s %7d  %s' % ('3 Boltz pose A into its cited structure', r3,
                             'pose A in the holo protein; no new labelling'))

    r4 = [r for r in struct['one'] if r.get('structure_source') == 'iupac_name']
    print('%-44s %7d  %s' % ('4 compositional label, one side missing', len(r4),
                             'resolve "same but R=X" against the resolved side'))

    r5 = [r for r in struct['neither'] if r.get('structure_source') == 'not_derivable']
    r5pdf = [r for r in r5 if r['_paper_acc']]
    print('%-44s %7d  %s' % ('5 R-group / SI table extraction', len(r5),
                             'parse the paper\'s own tables; %d have a pocket to land in' % len(r5pdf)))

    # What each route could reach, if it cleared the same guards the built rows cleared. The
    # measured pass rate is applied rather than assumed: of the candidates that reached the
    # component check, this fraction became training rows.
    if os.path.exists(a.arm):
        reached = tr + sum(n for k, n in drops.items() if not k.startswith('no UniProt'))
        rate = tr / reached if reached else 0
        print('\nmeasured pass rate past the component/leakage guards: %.1f%% (%d of %d)'
              % (100 * rate, tr, reached))
        print('route 1 would add about %d rows; route 2 about %d; route 3 about %d'
              % (len(r1) * rate, len(r2) * rate, r3 * rate))
        print('(route 3 is quoted at the same rate although posing REPLACES the guard that '
              'rejected it, so its real yield is higher -- it is the one route whose candidates '
              'are known to have a real pocket and a real target already.)')

    # ---- where the no-structure mass actually lives, by paper --------------------------------
    print('\ntop papers by recoverable-but-structureless pairs (route 4+5):')
    per = collections.Counter(r['pmid'] for r in r4 + r5)
    acc = {r['pmid']: bool(r['_paper_acc']) for r in r4 + r5}
    for pm, n in per.most_common(12):
        print('    %-12s %4d pairs   paper has accessions: %s' % (pm, n, acc.get(pm)))
    print('    %d papers hold %d of the %d (%s)'
          % (12, sum(n for _, n in per.most_common(12)), len(r4) + len(r5),
             pct(sum(n for _, n in per.most_common(12)), len(r4) + len(r5))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
