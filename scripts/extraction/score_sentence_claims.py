#!/usr/bin/env python3
"""Score generated rationale sentences on what they CLAIM, not on how they are formatted.

WHY THIS EXISTS. `eval_sft.py`'s summary is blind to the two failures that mattered most on this
arm. It reported `sentences_naming_a_residue = 0.000` for a checkpoint whose sentences name a
residue 16% of the time, because its regex wants `SER92` and authors write `Cys95`, `Arg-108`,
`E274`. And every format metric looked healthy on a checkpoint that had collapsed onto one template
-- 100% of sentences opening "The authors explain", 98% inventing "compound 11" -- because a
collapsed sentence is perfectly well-formed. Checkpoint selection on those numbers picked the worst
of ten.

So this scores three things the summary cannot see:

  DIVERSITY. Distinct sentences, distinct six-word openings, and the rate of the single most common
  opening. One template repeated 262 times scores 1.000 on validity and is worthless.

  GROUNDING. A residue named in the sentence, matched tolerantly against the measured contact table
  that was in the prompt. A sentence citing a residue that is not in the pocket is worse than one
  citing none, so invented and grounded residues are counted separately.

  CLAIM TRUTH. Where a sentence makes a claim that the two structures settle -- the analogue is
  longer or bulkier, a hydrogen-bond donor was lost, a ring was removed -- the claim is checked
  against RDKit descriptors of the input and analogue. This is the only metric here that can say a
  sentence is WRONG rather than merely unlike the reference, and it is what turned "is all the
  reasoning garbage?" from an opinion into a number.

Claims are only checked when a sentence makes one, so `n` differs per claim and per checkpoint. A
checkpoint that stops making checkable claims will show a high truth rate on a tiny `n`; both
columns are printed for exactly that reason.

    python score_sentence_claims.py --gen <run>/eval_ep1/generations.jsonl <run>/eval_ep3/...
"""
import argparse
import collections
import json
import os
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

AA3 = ('ala arg asn asp cys gln glu gly his ile leu lys met phe pro ser thr trp tyr val').split()
# Author notation as actually written: Cys95, CYS95, Cys-95, C95, Arg-108. The one-letter form is
# restricted to the 20 amino-acid letters followed by 2-4 digits, which is what keeps it from
# matching "C7" in a bond description or "compound 11".
RE_RES3 = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b' % '|'.join(AA3), re.I)
RE_RES1 = re.compile(r'\b([ACDEFGHIKLMNPQRSTVWY])[\s\-]?(\d{2,4})\b')
ONE_TO_THREE = {'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE', 'G': 'GLY',
                'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU', 'M': 'MET', 'N': 'ASN',
                'P': 'PRO', 'Q': 'GLN', 'R': 'ARG', 'S': 'SER', 'T': 'THR', 'V': 'VAL',
                'W': 'TRP', 'Y': 'TYR'}

POCKET_WORDS = ('pocket subpocket cleft groove channel cavity site hydrophobic h-bond hydrogen '
                'bond steric clash contact buried solvent exposed helix loop backbone side chain '
                'sidechain pi-stack stacking salt bridge halogen occupies occupying fills filling '
                'accommodat shape complementar').split()

WEAKER = ('weaker less lower loss lost reduced reduces decreas diminish abolish worse poorer '
          'drop').split()


def residues(text):
    """-> set of normalised residue tokens the sentence names, e.g. {'CYS95'}."""
    out = set()
    for m in RE_RES3.finditer(text):
        out.add('%s%s' % (m.group(1).upper(), m.group(2)))
    for m in RE_RES1.finditer(text):
        out.add('%s%s' % (ONE_TO_THREE[m.group(1)], m.group(2)))
    return out


def desc(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    return {'heavy': m.GetNumHeavyAtoms(),
            'hbd': rdMolDescriptors.CalcNumHBD(m),
            'hba': rdMolDescriptors.CalcNumHBA(m),
            'rings': rdMolDescriptors.CalcNumRings(m),
            'rotb': rdMolDescriptors.CalcNumRotatableBonds(m),
            'clogp': Descriptors.MolLogP(m),
            'tpsa': rdMolDescriptors.CalcTPSA(m)}


# Each claim: a matcher on the sentence, and a predicate over (input desc, analogue desc) that is
# True when the structures bear the claim out. The analogue is what the model proposed, so a claim
# is checked against the model's OWN molecule -- a sentence may be internally consistent and still
# describe a bad idea, which is what the chemist panel is for.
CLAIMS = [
    ('longer/bulkier',
     re.compile(r'\b(longer|larger|bulkier|bigger|extend|grow|added|additional|more '
                r'sterically|increased size)', re.I),
     lambda a, b: b['heavy'] > a['heavy']),
    ('shorter/smaller',
     re.compile(r'\b(shorter|smaller|truncat|trim|less bulky|reduced size|removal of)', re.I),
     lambda a, b: b['heavy'] < a['heavy']),
    ('lost H-bond donor',
     re.compile(r'\b(loss|lost|removal|absence|lack)\b[^.]{0,40}\b(h-?bond donor|hydrogen[- ]'
                r'bond donor|donor|nh|oh|hydroxyl|amine)', re.I),
     lambda a, b: b['hbd'] < a['hbd']),
    ('gained H-bond donor/acceptor',
     re.compile(r'\b(gain|new|additional|extra|introduc)\w*\b[^.]{0,40}\b(h-?bond|hydrogen[- ]'
                r'bond|donor|acceptor)', re.I),
     lambda a, b: b['hbd'] > a['hbd'] or b['hba'] > a['hba']),
    ('more lipophilic',
     re.compile(r'\b(more lipophilic|increased lipophilic|more hydrophobic|greasier)', re.I),
     lambda a, b: b['clogp'] > a['clogp']),
    # The removal verb must govern the RING, and the ring must not be a ring HETEROATOM. The old
    # pattern was (ring-word ... removal-verb) in either order within 30 characters, which fired on
    # "Replacing pyridyl with phenyl should remove the ring nitrogen's 3.53 A proximity to SER92.CA"
    # -- a ring SWAP that removes a contact, not a ring. Ring count is correctly unchanged there, so
    # all 9 such sentences scored false and dragged one arm's claims-true rate to 31% on a
    # denominator of 13. Excluding them it was 4/4. A claim matcher that misfires is worse than one
    # that abstains: it manufactures a difference between arms out of one phrasing habit.
    #
    # The original "replac* with (alkyl|chain|methyl)" branch is GONE rather than tightened. Every
    # form of it fired on replacements that remove no ring at all -- "Replacing the hydroxymethyl
    # side chain with a methyl", "Replacing the thienyl chlorine with methyl" -- and the one case it
    # should catch, "Replacing the five-membered fused ring with an ethyl-linked thiazolidine",
    # swaps one ring for another, so the ring count is correctly unchanged and the claim is still
    # false. Distinguishing those needs to know whether the replacement group is itself a ring,
    # which the sentence does not reliably say. So this claim now abstains on replacements and
    # fires only on an explicit removal verb governing a ring: "Replacing the phenyl with a methyl"
    # is a false negative we accept, because a missed claim costs a row of denominator while a
    # misfired one moves the arm's score.
    ('ring removed',
     re.compile(r'\b(remov|delet|excis)\w*\s+(the\s+|a\s+|an\s+)?(\w+\s+){0,2}'
                r'(?!ring\s+(nitrogen|oxygen|sulfur|sulphur|heteroatom))'
                r'(ring|phenyl|pyridyl|pyridine|pyrimidine|furan|thiophene|aryl)\b', re.I),
     lambda a, b: b['rings'] < a['rings']),
    ('more rigid',
     re.compile(r'\b(more rigid|rigidif|constrain|reduced flexibility|less flexible)', re.I),
     lambda a, b: b['rotb'] < a['rotb']),
    ('more flexible',
     re.compile(r'\b(more flexible|greater flexibility|rotational freedom|more freely)', re.I),
     lambda a, b: b['rotb'] > a['rotb']),
]


def score(path, inputs, tables):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    sents = [(r.get('gen_sentence') or '').strip() for r in rows]
    nonempty = [s for s in sents if s]

    st = {'n': n, 'empty_sentence': n - len(nonempty)}
    st['distinct_sentences'] = len(set(nonempty))
    opens = collections.Counter(' '.join(s.split()[:6]).lower() for s in nonempty)
    st['distinct_openings'] = len(opens)
    top_open, top_n = (opens.most_common(1) or [('', 0)])[0]
    st['top_opening'] = top_open
    st['top_opening_frac'] = top_n / max(1, len(nonempty))
    st['says_weaker_frac'] = sum(
        1 for s in nonempty if any(w in s.lower() for w in WEAKER)) / max(1, len(nonempty))
    st['pocket_vocab_frac'] = sum(
        1 for s in nonempty if any(w in s.lower() for w in POCKET_WORDS)) / max(1, len(nonempty))

    # ---- residue grounding against the contact table ----------------------------------------
    named = grounded = invented = 0
    for r, s in zip(rows, sents):
        res = residues(s)
        if not res:
            continue
        # `reference_residues` is the label's residues; the TABLE is what the prompt showed. The
        # table is the pocket the model could actually see, so it is the only fair denominator --
        # but it lives in the ARM ROWS, not in generations.jsonl, which carries only the label's
        # residues. Reading `table_residues` off the generation row therefore always missed, fell
        # through to the label's 3-residue list, and scored every arm at 12-18% "grounded" while
        # eval_sft.py, measuring against the real table, had the same files at 97-100%. A sentence
        # naming a correct pocket residue the label happened not to mention was counted as
        # invented. Joined by `pair` from the arm rows now; no silent fallback.
        table = {t.split('.')[0].upper() for t in (tables.get(r['pair']) or [])}
        if not table:
            continue
        named += 1
        if res <= table:
            grounded += 1
        else:
            invented += 1
    st['sentences_naming_a_residue'] = named / max(1, len(nonempty))
    st['residue_grounded_n'] = named
    st['residue_grounded_frac'] = grounded / named if named else None

    # ---- claim truth -------------------------------------------------------------------------
    per_claim = {}
    ok_rows = bad_rows = 0
    for r, s in zip(rows, sents):
        # The INPUT molecule, which `generations.jsonl` does not carry -- it holds the label's
        # analogue as `reference_smiles` and the model's as `gen_smiles`. Scoring "is the analogue
        # longer?" needs the thing it is longer THAN, so the input is joined in from the arm's own
        # val rows by `pair`. Falling back on `reference_smiles` would silently compare the model's
        # analogue against the label's analogue and call the difference a claim about the edit.
        a = desc(inputs.get(r['pair']))
        b = desc(r.get('gen_smiles_canonical') or r.get('gen_smiles'))
        if not a or not b or not s:
            continue
        verdicts = []
        for name, rx, pred in CLAIMS:
            if rx.search(s):
                good = bool(pred(a, b))
                d = per_claim.setdefault(name, [0, 0])
                d[0] += 1
                d[1] += good
                verdicts.append(good)
        if verdicts:
            if all(verdicts):
                ok_rows += 1
            else:
                bad_rows += 1
    st['rows_with_a_checkable_claim'] = ok_rows + bad_rows
    st['all_claims_true_frac'] = ok_rows / (ok_rows + bad_rows) if (ok_rows + bad_rows) else None
    st['per_claim'] = {k: {'n': v[0], 'true_frac': v[1] / v[0]} for k, v in sorted(per_claim.items())}
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', nargs='+', required=True)
    ap.add_argument('--arm-rows', required=True,
                    help="the arm's sft_pocket.jsonl, read for the val rows' input SMILES")
    ap.add_argument('--json-out', default=None)
    ap.add_argument('--samples', type=int, default=0, help='print N sentences per checkpoint')
    a = ap.parse_args()

    inputs, tables = {}, {}
    for l in open(a.arm_rows):
        r = json.loads(l)
        if r['split'] != 'val':
            continue
        if r.get('input_smiles'):
            inputs[r['pair']] = r['input_smiles']
        if r.get('table_residues'):
            tables[r['pair']] = r['table_residues']
    print('val rows joined: %d with input SMILES, %d with a contact table'
          % (len(inputs), len(tables)))

    allst = {}
    for p in a.gen:
        # run/eval dir, not just the eval dir: every run has a directory called `eval_ep3`, so a
        # basename tag made two different runs collide in this dict and one overwrote the other --
        # the table printed looked complete and was silently missing an arm.
        d = os.path.dirname(os.path.abspath(p))
        tag = '%s/%s' % (os.path.basename(os.path.dirname(d)), os.path.basename(d))
        allst[tag] = score(p, inputs, tables)

    cols = [('distinct_sentences', '%4d'), ('distinct_openings', '%4d'),
            ('top_opening_frac', '%5.1f%%'), ('says_weaker_frac', '%5.1f%%'),
            ('pocket_vocab_frac', '%5.1f%%'), ('sentences_naming_a_residue', '%5.1f%%'),
            ('residue_grounded_frac', '%5.1f%%'), ('all_claims_true_frac', '%5.1f%%')]
    hdr = ['distinct', 'openings', 'top-open', 'weaker', 'pocket', 'names-res', 'grounded',
           'claims-ok']
    w = max(10, max(len(t) for t in allst))
    print('%-*s %s' % (w, '', ' '.join('%9s' % h for h in hdr)))
    for tag, st in allst.items():
        cells = []
        for k, fmt in cols:
            v = st[k]
            if v is None:
                cells.append('%9s' % 'n/a')
            elif fmt.endswith('%%'):
                cells.append('%9s' % (fmt % (100 * v)))
            else:
                cells.append('%9s' % (fmt % v))
        print('%-*s %s   (res n=%d, claim n=%d)'
              % (w, tag, ' '.join(cells), st['residue_grounded_n'],
                 st['rows_with_a_checkable_claim']))

    for tag, st in allst.items():
        print('\n%s  top opening %r at %.1f%%' % (tag, st['top_opening'],
                                                  100 * st['top_opening_frac']))
        for k, v in st['per_claim'].items():
            print('    %-28s n=%3d  true %5.1f%%' % (k, v['n'], 100 * v['true_frac']))

    if a.samples:
        for p in a.gen:
            tag = os.path.basename(os.path.dirname(p))
            rows = [json.loads(l) for l in open(p)]
            print('\n--- %s sample ---' % tag)
            for r in rows[:a.samples]:
                print('  %s' % (r.get('gen_sentence') or '').strip())

    if a.json_out:
        json.dump(allst, open(a.json_out, 'w'), indent=1)
        print('\nwrote %s' % a.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
