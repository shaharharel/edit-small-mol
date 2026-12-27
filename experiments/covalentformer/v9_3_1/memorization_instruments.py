#!/usr/bin/env python3
"""PUBLICATION VOCABULARY and CHEMISTRY, as SEPARATE instruments from templates.

A single "memorization" verdict over templates, publication vocabulary and chemistry would collapse
three different answers. Templates are measured by the cross-paper near-duplicate sweep; these two
are measured here, and each reports against its own null.

PUBLICATION VOCABULARY -- does a rationale's wording identify its publication? Nearest-neighbour
paper agreement: for each distinct text, take its most vocabulary-similar OTHER text and ask whether
that neighbour comes from the same publication. **The base rate is the null and it is low**: with
~1,200 texts over ~880 papers most publications contribute one or two texts, so a random neighbour
shares the paper rarely. Agreement far above the base rate means the vocabulary carries publication
identity -- which is the quantity that turned out to be 85.4% of an apparent specificity gap.

CHEMISTRY -- does the rationale track the MOLECULE rather than the paper? Measured WITHIN a single
publication, which holds paper identity fixed by construction: for same-paper text pairs, is
vocabulary overlap higher when the two parents are more similar? If reasoning tracked only the
paper, parent similarity would carry no signal within it.

NEITHER IS A VERDICT ABOUT THE MODEL. Both describe the SOURCE SUPERVISION. A model fitting targets
whose wording identifies their publication is being offered paper identity to learn; whether it
learns it is a separate measurement on generations.
"""
import argparse
import collections
import importlib.util
import itertools
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_rs = _load("reasoning_specificity", "reasoning_specificity.py")
_ssq = _load("source_supervision_quality", "source_supervision_quality.py")

from rdkit import Chem, DataStructs, RDLogger                            # noqa: E402
from rdkit.Chem import rdFingerprintGenerator                            # noqa: E402

RDLogger.DisableLog("rdApp.*")
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
                                                 includeChirality=True)
FP_POLICY = "Morgan r=2, 2048 bits, chirality ON"


def publication_vocabulary(units, paper_of):
    toks = {k: set(_rs.TOKEN_RE.findall(t.lower())) for k, t in units}
    toks = {k: v for k, v in toks.items() if v}
    keys = sorted(toks)
    per_paper = collections.Counter(paper_of[k] for k in keys)
    n = len(keys)
    # The null: probability a RANDOM other text shares the paper.
    base = (sum(c * (c - 1) for c in per_paper.values()) / (n * (n - 1))) if n > 1 else None
    agree = 0
    ties = 0
    for k in keys:
        s = toks[k]
        best, best_keys = -1.0, []
        for o in keys:
            if o == k:
                continue
            j = len(s & toks[o]) / len(s | toks[o])
            if j > best:
                best, best_keys = j, [o]
            elif j == best:
                best_keys.append(o)
        if best <= 0:
            continue
        if len(best_keys) > 1:
            ties += 1
        if any(paper_of[o] == paper_of[k] for o in best_keys):
            agree += 1
    rate = agree / n if n else None
    return {
        "n_texts": n,
        "nearest_neighbour_same_paper": agree,
        "nearest_neighbour_same_paper_rate": rate,
        "base_rate_null": base,
        "lift_over_null": (rate / base) if (rate is not None and base) else None,
        "ties_counted_as_agreement_if_any_neighbour_matches": ties,
        "interpretation": ("agreement far above the base rate means the WORDING carries publication "
                           "identity. The base rate is low by construction here because most "
                           "publications contribute one or two distinct texts."),
        "token_policy": _rs.TOKEN_POLICY,
    }


def _fp(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return _GEN.GetFingerprint(m) if m is not None else None


def chemistry_within_paper(rows, field, min_pairs=30):
    """Within ONE publication, does vocabulary overlap track PARENT similarity?"""
    by_paper = collections.defaultdict(list)
    for r in rows:
        t = (r.get(field) or "").strip()
        p, par = r.get("paper_id"), r.get("parent_smiles")
        if t and p and par:
            by_paper[p].append((" ".join(t.lower().split()), par))
    pairs = []
    unparseable = 0
    for p, items in by_paper.items():
        uniq = {}
        for norm, par in items:
            uniq.setdefault(norm, par)
        if len(uniq) < 2:
            continue
        ks = sorted(uniq)
        fps = {}
        for k in ks:
            f = _fp(uniq[k])
            if f is None:
                unparseable += 1
            else:
                fps[k] = f
        for a, b in itertools.combinations([k for k in ks if k in fps], 2):
            sa = set(_rs.TOKEN_RE.findall(a))
            sb = set(_rs.TOKEN_RE.findall(b))
            if not sa or not sb:
                continue
            pairs.append((DataStructs.TanimotoSimilarity(fps[a], fps[b]),
                          len(sa & sb) / len(sa | sb)))
    if len(pairs) < min_pairs:
        return {"examinable": False, "n_pairs": len(pairs),
                "reason": f"fewer than {min_pairs} same-paper pairs with parseable parents; "
                          f"not_examinable rather than a correlation of zero"}
    pairs.sort()
    half = len(pairs) // 2
    lo = [v for _, v in pairs[:half]]
    hi = [v for _, v in pairs[-half:]]
    return {
        "examinable": True,
        "n_pairs": len(pairs),
        "unparseable_parents": unparseable,
        "fingerprint": FP_POLICY,
        "design": ("same-publication pairs ONLY, which holds paper identity fixed by construction; "
                   "pairs split at the MEDIAN parent similarity"),
        "parent_similarity_median": statistics.median([s for s, _ in pairs]),
        "vocab_overlap_median_LOW_parent_similarity": statistics.median(lo),
        "vocab_overlap_median_HIGH_parent_similarity": statistics.median(hi),
        "difference_high_minus_low": statistics.median(hi) - statistics.median(lo),
        "no_significance_test": ("each text appears in many pairs, so the pairs are not "
                                 "independent and any p-value over them would be manufactured"),
        "interpretation": ("a positive difference means that WITHIN one publication, rationales "
                           "about more similar molecules share more vocabulary -- the reasoning "
                           "tracks chemistry beyond paper identity. A difference near zero means "
                           "the wording is a property of the publication, not of the molecule."),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--field", default="hypothesis", choices=("hypothesis", "strategy"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = _ssq.rows_of(a.train)
    if not rows:
        print("REFUSED: empty input.", file=sys.stderr)
        return 3
    units, paper_of, _ = _ssq.distinct_units(rows, a.field)
    pv = publication_vocabulary(units, paper_of)
    ch = chemistry_within_paper(rows, a.field)

    out = {"field": a.field, "publication_vocabulary": pv, "chemistry_within_paper": ch,
           "reported_separately": ("templates, publication vocabulary and chemistry are THREE "
                                   "instruments; a single memorization verdict over them would "
                                   "collapse three different answers"),
           "scope": "the SOURCE SUPERVISION, not the model"}
    print(f"MEMORIZATION INSTRUMENTS -- field={a.field}  (SOURCE supervision)")
    print(f"  PUBLICATION VOCABULARY  nearest-neighbour same-paper "
          f"{pv['nearest_neighbour_same_paper']}/{pv['n_texts']} = "
          f"{pv['nearest_neighbour_same_paper_rate']:.3f}")
    print(f"    base-rate null {pv['base_rate_null']:.5f}   LIFT {pv['lift_over_null']:.1f}x")
    if ch["examinable"]:
        print(f"  CHEMISTRY within paper   {ch['n_pairs']} same-paper pairs, split at median "
              f"parent similarity {ch['parent_similarity_median']:.3f}")
        print(f"    vocab overlap  LOW-similarity {ch['vocab_overlap_median_LOW_parent_similarity']:.4f}"
              f"   HIGH-similarity {ch['vocab_overlap_median_HIGH_parent_similarity']:.4f}"
              f"   diff {ch['difference_high_minus_low']:+.4f}")
    else:
        print(f"  CHEMISTRY within paper   not_examinable: {ch['reason']}")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
