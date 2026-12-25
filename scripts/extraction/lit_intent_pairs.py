#!/usr/bin/env python
"""Build the matched pairs an intent describes, instead of looking them up.

Retrieval against the pre-built MMP corpus (shared_pairs_deduped.csv) returned pairs for
5 of 92 directional SMARTS, which looked like bad SMARTS and was not. Counting matches
over all ChEMBL molecules on the same targets:

    HDAC review       1,544 'from' molecules -> 613 'to'
    COX-2 review        990 -> 11,  313 -> 561
    aromatase review     25 -> 386,  35 -> 5

The molecules are there in quantity. shared_pairs_deduped.csv is the within-cross-assay
MMP subset, so it requires both molecules to already sit in a single-cut MMP pair on that
target -- a condition almost none of these literature edits meet. The pool was wrong, not
the patterns. So pairs are CONSTRUCTED here: take the target's molecules matching each
side of the transformation and pair them when they are otherwise near-identical.

Three rules, each one earned:

  standard_relation = '='   A censored inactive (">5700 nM") is stored as the bare number,
                            and pairing it against a potent analogue gives a delta that is
                            a lower bound, not a measurement.
  same assay_id           Cross-assay pairs carry inter-lab noise on top of the edit; the
                            whole within-assay policy of this project exists for that.
  Tanimoto >= --min-tc     The two molecules must differ by roughly this edit and not much
                            else, which is what makes the author's reason apply to them.

And NO potency floor: for literature intent the INTENT is the label and the delta is an
attribute. The explained edits have a median |delta| of 0.40 log, so a 0.5-log floor
selects away from exactly the pairs an intent is attached to.

Usage:
  python scripts/extraction/lit_intent_pairs.py \
      --intents data/lit_extract/intents --packets data/lit_extract/round4 \
      --out data/lit_extract/intent_pairs.csv
"""
import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS

sys.path.insert(0, str(Path(__file__).parent))
from lit_residue_align import paper_target  # noqa: E402

RDLogger.DisableLog('rdApp.*')
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

ACT_Q = """
SELECT cs.canonical_smiles, md.chembl_id, act.assay_id, act.standard_value,
       act.standard_type, act.standard_units
FROM target_dictionary td
JOIN assays a            ON a.tid = td.tid
JOIN activities act      ON act.assay_id = a.assay_id
JOIN molecule_dictionary md ON md.molregno = act.molregno
JOIN compound_structures cs ON cs.molregno = act.molregno
WHERE td.chembl_id = ?
  AND act.standard_relation = '='
  AND act.standard_value > 0
  AND act.standard_units = 'nM'
  AND act.standard_type IN ('IC50','Ki','Kd','EC50')
  AND cs.canonical_smiles IS NOT NULL
"""


def target_activities(cx, tgt):
    """assay_id -> [(smiles, chembl_id, pM-free nM value, type)], one row per molecule."""
    by_assay = defaultdict(dict)
    for smi, cid, aid, val, typ, _u in cx.execute(ACT_Q, (tgt,)):
        # one value per (assay, molecule): keep the first, they are duplicates of one measurement
        by_assay[(aid, typ)].setdefault(cid, (smi, float(val)))
    return by_assay


def _frag_outside_mcs(mol, mcs_match):
    """Atom indices of mol outside the MCS, and the count of connected fragments there."""
    keep = set(range(mol.GetNumAtoms())) - set(mcs_match)
    if not keep:
        return keep, 0
    # connected components over the induced subgraph
    seen, comps = set(), 0
    for a in keep:
        if a in seen:
            continue
        comps += 1
        stack = [a]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            for nb in mol.GetAtomWithIdx(x).GetNeighbors():
                j = nb.GetIdx()
                if j in keep and j not in seen:
                    stack.append(j)
    return keep, comps


def clean_single_edit(ma, mb, pf, pt, timeout=20, slack=2):
    """Is this pair a single-site change, and is the matched group AT the changed site?

    Tanimoto >= 0.60 alone was far too weak. A chemist review of 111 retrieved pairs scored
    only 47 as cleanly the stated edit; 49 were 'partly' -- the described edit was present
    but the pair differed elsewhere too, so the author's reason does not explain that pair's
    delta -- and 15 were outright wrong. Three mechanisms were named, and all three are
    exactly what this function tests:

      multi-site contamination (the dominant mode, 49/111): a clean pair leaves ONE
        connected fragment outside the MCS on each side, so count them.
      unanchored SMARTS: the pattern matched the right group sitting at the WRONG place --
        in one pair a 'cyclohexyl -> THP' retrieval had the cyclohexyl on the piperazine and
        the THP on a spiro nitrogen, the real changes being pyridyl->THP and
        cyclohexyl->cycloheptyl. So require the match to OVERLAP the changed region.
      deletion sold as substitution: the 'to' group was on an unrelated ring while the
        'from' group had simply been removed. Overlap on both sides catches that too.
    """
    try:
        mcs = rdFMCS.FindMCS([ma, mb], ringMatchesRingOnly=True, completeRingsOnly=True,
                             timeout=timeout)
    except Exception:
        return False, 'mcs_error'
    if mcs.canceled or not mcs.smartsString:
        return False, 'mcs_timeout'
    core = Chem.MolFromSmarts(mcs.smartsString)
    if core is None:
        return False, 'mcs_unparsable'
    hit_a, hit_b = ma.GetSubstructMatch(core), mb.GetSubstructMatch(core)
    if not hit_a or not hit_b:
        return False, 'mcs_nomatch'
    out_a, comp_a = _frag_outside_mcs(ma, hit_a)
    out_b, comp_b = _frag_outside_mcs(mb, hit_b)
    if comp_a > 1 or comp_b > 1:
        return False, 'multi_site'
    # The matched group must COVER the changed site, not merely touch it.
    #
    # Overlap alone was too weak and let 6 of the 7 surviving wrong pairs through. Every
    # one had a changed fragment far larger than the group the author named:
    #   NO2 -> CF3 retrieved an -OCF3 (changed fragment O,C,F,F,F against CF3's C,F,F,F),
    #   a pyrazole -> pyridine "ring swap" where twelve atoms differed on each side,
    #   a cyclohexyl -> NMe2-cyclohexyl where the ring had no counterpart at all,
    #   an N-alkylation where the two patterns matched DIFFERENT rings in the two molecules.
    # Requiring the changed fragment to be contained in the matched group (plus `slack`
    # atoms for the attachment) is what distinguishes "the stated edit IS the difference"
    # from "the stated group appears somewhere and other things also changed".
    def covered(mol, patt, out, tag):
        if not out:
            return True, ''
        best = None
        for m in mol.GetSubstructMatches(patt):
            ms = set(m)
            if not (ms & out):
                continue
            extra = len(out - ms)
            if best is None or extra < best:
                best = extra
        if best is None:
            return False, tag + '_not_at_changed_site'
        if best > slack:
            return False, tag + '_smaller_than_change'
        return True, ''

    ok, why = covered(ma, pf, out_a, 'from')
    if not ok:
        return False, why
    ok, why = covered(mb, pt, out_b, 'to')
    if not ok:
        return False, why
    return True, 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--min-tc', type=float, default=0.60)
    ap.add_argument('--max-pairs-per-intent', type=int, default=400)
    ap.add_argument('--strict', action='store_true',
                    help='require the pair to be a single-site change WITH the matched '
                         'group at that site (see clean_single_edit). Without it, 42%% of '
                         'retrieved pairs were cleanly the stated edit on a chemist review.')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cx = sqlite3.connect(a.chembl_db)
    files = sorted(Path(a.intents).glob('*.json'))
    w = csv.writer(open(a.out, 'w', newline=''))
    w.writerow(['doc_file', 'intent_id', 'target_chembl_id', 'assay_id', 'std_type',
                'mol_a_id', 'mol_b_id', 'mol_a', 'mol_b', 'value_a', 'value_b', 'delta',
                'tanimoto', 'intent_type', 'pocket_related', 'purpose'])

    print(f"{'file':26} {'target':14} {'mols':>6} {'intents':>7} {'retrieved':>9} {'pairs':>8}")
    print('-' * 76)
    grand, rows_per_intent = 0, []
    rejected = Counter()
    conflict_total = 0
    for f in files:
        d = json.loads(f.read_text())
        doc = d.get('paper', {}).get('doc_id')
        pk = Path(a.packets) / f'doc_{doc}.json'
        if not pk.exists():
            pk = Path(a.packets) / f'{f.stem}.json'
        if not pk.exists():
            continue
        packet = json.loads(pk.read_text())
        tgt = paper_target(cx, [p['assay_id'] for p in packet.get('pairs', [])])
        # SINGLE PROTEIN only. Without this gate two papers resolved to CHEMBL612545
        # ("Unchecked", 176,773 molecules) and CHEMBL364 (Plasmodium falciparum, an
        # ORGANISM target carrying whole-cell potency), and "the same target" means
        # nothing there -- 2,020 of 5,701 retrieved pairs came from those three papers.
        ttype = cx.execute('SELECT target_type FROM target_dictionary WHERE chembl_id = ?',
                           (tgt,)).fetchone() if tgt else None
        if not ttype or ttype[0] != 'SINGLE PROTEIN':
            print(f'{f.name[:26]:26} {str(tgt)[:14]:14} SKIPPED: target_type '
                  f'{ttype[0] if ttype else "unresolved"}')
            continue
        its = [it for it in d.get('intents', [])
               if (it.get('transformation') or {}).get('smarts_from')
               and (it.get('transformation') or {}).get('smarts_to')]
        if not tgt or not its:
            continue

        by_assay = target_activities(cx, tgt)
        nmol = len({cid for v in by_assay.values() for cid in v})
        cache = {}

        def prep(smi):
            if smi not in cache:
                m = Chem.MolFromSmiles(smi)
                cache[smi] = (m, FPGEN.GetFingerprint(m)) if m else (None, None)
            return cache[smi]

        # Unique molecules once. The first version matched both SMARTS inside the assay
        # loop, so every molecule was re-tested once per assay it appears in and once per
        # intent -- O(intents x assays x molecules) substructure matches, which did not
        # finish on the 10,633-molecule HDAC target.
        uniq = {}
        for mols in by_assay.values():
            for cid, (smi, _v) in mols.items():
                uniq.setdefault(cid, smi)

        n_hit, n_pairs = 0, 0
        seen_pairs, sign_conflicts = {}, set()
        for it in its:
            tr = it['transformation']
            pf = Chem.MolFromSmarts(tr['smarts_from'])
            pt = Chem.MolFromSmarts(tr['smarts_to'])
            if pf is None or pt is None:
                continue
            side = {}
            for cid, smi in uniq.items():
                m, _fp = prep(smi)
                if m is None:
                    continue
                hf, ht = m.HasSubstructMatch(pf), m.HasSubstructMatch(pt)
                if hf != ht:
                    side[cid] = 'a' if hf else 'b'
            if not side:
                rows_per_intent.append(0)
                continue
            got = 0
            for (aid, typ), mols in by_assay.items():
                lhs = [(c, mols[c][0], mols[c][1], prep(mols[c][0])[1])
                       for c in mols if side.get(c) == 'a']
                rhs = [(c, mols[c][0], mols[c][1], prep(mols[c][0])[1])
                       for c in mols if side.get(c) == 'b']
                if not lhs or not rhs:
                    continue
                for cid_a, smi_a, val_a, fp_a in lhs:
                    sims = DataStructs.BulkTanimotoSimilarity(fp_a, [r[3] for r in rhs])
                    for (cid_b, smi_b, val_b, _fp), tc in zip(rhs, sims):
                        if tc < a.min_tc:
                            continue
                        if a.strict:
                            ok, why_not = clean_single_edit(
                                prep(smi_a)[0], prep(smi_b)[0], pf, pt)
                            if not ok:
                                rejected[why_not] += 1
                                continue
                        # One molecule pair measured under two assays is ONE pair, not two.
                        # The reviewer found r021's diclofenac/lumiracoxib listed twice with
                        # delta -0.357 (IC50) and +0.574 (Ki), and r013's "two pairs" were
                        # one pair under two assays. Keep the first and record the conflict.
                        mk = (cid_a, cid_b)
                        if mk in seen_pairs:
                            prev = seen_pairs[mk]
                            if prev * (math.log10(val_a) - math.log10(val_b)) < 0:
                                sign_conflicts.add(mk)
                            continue
                        seen_pairs[mk] = math.log10(val_a) - math.log10(val_b)
                        # positive delta = the analogue is the more potent of the two
                        delta = math.log10(val_a) - math.log10(val_b)
                        w.writerow([f.name, it['intent_id'], tgt, aid, typ, cid_a, cid_b,
                                    smi_a, smi_b, val_a, val_b, round(delta, 3),
                                    round(tc, 3), it.get('intent_type'),
                                    it.get('pocket_related'), (it.get('purpose') or '')[:120]])
                        got += 1
                        if got >= a.max_pairs_per_intent:
                            break
                    if got >= a.max_pairs_per_intent:
                        break
                if got >= a.max_pairs_per_intent:
                    break
            if got:
                n_hit += 1
            n_pairs += got
            rows_per_intent.append(got)
        conflict_total += len(sign_conflicts)
        grand += n_pairs
        print(f'{f.name[:26]:26} {str(tgt)[:14]:14} {nmol:6d} {len(its):7d} '
              f'{n_hit:9d} {n_pairs:8d}')

    print('-' * 76)
    nz = sum(1 for x in rows_per_intent if x)
    print(f'{len(rows_per_intent)} directional SMARTS tested, {nz} retrieved at least one '
          f'({nz / max(1, len(rows_per_intent)):.0%}), {grand:,} intent-labelled pairs')
    print(f'wrote {a.out}')
    if rejected:
        print('rejected candidate pairs by reason: ' + ', '.join(
            f'{k} {v:,}' for k, v in rejected.most_common()))
    if conflict_total:
        print(f'{conflict_total} molecule pairs had OPPOSITE-SIGN deltas across assays '
              f'(kept the first; these are the ones to distrust)')
    capped = sum(1 for x in rows_per_intent if x >= a.max_pairs_per_intent)
    if capped:
        print(f'NOTE {capped} intents hit the --max-pairs-per-intent cap of '
              f'{a.max_pairs_per_intent}; their true counts are higher')


if __name__ == '__main__':
    main()
