"""Measure rule-baseline applicability and generation yield on development parents.

THE QUESTION. Earlier smoke tests returned 12-15 no-match outcomes per 20 attempts. That is either
(a) intrinsic vocabulary coverage -- the mined transform set genuinely has no compatible site on
most molecules -- or (b) an implementation defect that makes compatible transforms look
incompatible. These demand opposite responses, so the two must be separated before either baseline
is allowed to score.

WHAT IS MEASURED, PER PARENT
  n_applicable      transforms whose `before` matches, via the SAME template the reaction fires
  n_site_combos     applicable transform x distinct matching site pairs
  status breakdown  over K scheduled attempts, with attempts SPENT on failure

Separating (a) from (b) needs both numbers. If n_applicable is near zero the vocabulary is thin;
if n_applicable is healthy while attempts still return no_match, eligibility and execution disagree
and that is a bug. A no_match attempt drawn when n_applicable > 0 is the diagnostic signature of
(b), so it is counted separately as `inconsistent_no_match`.

WHAT THIS SCRIPT MUST NOT DO. It does not resample, reorder, filter or retry. Sampling is left
exactly as the baselines ship, because a yield measured under a kinder sampling policy is not the
yield the baseline will have when it scores.

Parents come from the PROVISIONAL development partition and are chosen to span heavy-atom count and
scaffold, never from the pilot programme or any reserved component.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))


def pick_parents(n: int, seed: int = 20261224) -> list:
    """Development parents spanning size and scaffold.

    Stratified by heavy-atom count so the result is not an accident of molecular size: a vocabulary
    that only fits small fragments would look fine on a sample of small molecules.
    """
    import random
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    from covalentformer_eval.adapters.v93_reference import V93Reference

    ref = V93Reference()
    pairs = ref.pairs

    # ENFORCE what this script's docstring asserts. It claimed parents are "never from the pilot
    # programme or any reserved component" and then applied no filter at all -- the property held
    # only because the component is 99 molecules out of 73,500, so a draw almost never hits one.
    # Checked on the 2026-12-24 run: 0 of 48 selected parents were in the component, so the
    # measurements taken before this filter existed are unaffected. An assertion a script makes
    # about itself should not depend on a sampling accident.
    from covalentformer_eval.baselines import exclusions as _ex
    _excl = _ex.fgfr4_exclusion(ref)
    pairs = pairs[~pairs["paper_id"].astype(str).isin(_excl.papers)]
    _held = set(_excl.molecules)
    col = "before_smiles" if "before_smiles" in pairs.columns else None
    if col is None:
        for c in ("parent_smiles", "mol_before", "smiles_before"):
            if c in pairs.columns:
                col = c
                break
    if col is None:
        raise SystemExit(f"no parent-SMILES column; have {list(pairs.columns)[:40]}")

    seen, cands = set(), []
    for smi in pairs[col].dropna().astype(str):
        if smi in seen:
            continue
        seen.add(smi)
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumHeavyAtoms() < 8:
            continue
        if _held:
            from covalentformer_eval.molkey import mol_key as _mk
            if _mk(smi).key in _held:
                continue              # a molecule of the held-out programme, reached another way
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        except Exception:
            continue
        cands.append((smi, m.GetNumHeavyAtoms(), sc))

    # Stratify by size band, then force scaffold diversity inside each band.
    bands = defaultdict(list)
    for smi, h, sc in cands:
        bands[min(h // 10, 5)].append((smi, h, sc))
    rng = random.Random(seed)
    out, used_scaffolds = [], set()
    per = max(1, n // max(1, len(bands)))
    for b in sorted(bands):
        rng.shuffle(bands[b])
        took = 0
        for smi, h, sc in bands[b]:
            if sc in used_scaffolds:
                continue
            used_scaffolds.add(sc)
            out.append({"smiles": smi, "heavy_atoms": h, "scaffold": sc, "size_band": b})
            took += 1
            if took >= per:
                break
    rng.shuffle(out)
    return out[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-parents", type=int, default=50)
    ap.add_argument("--attempts", type=int, default=20)
    ap.add_argument("--vocab", default="data/baselines/vocab_dev.json")
    ap.add_argument("--out", default="data/baselines/RULE_YIELD.json")
    ap.add_argument("--strip-attach", action="store_true",
                    help="Reproduce the PRE-FIX condition by discarding every attachment "
                         "constraint, as the old serialiser did by omitting `attach` from the "
                         "JSON. This is the A/B that separates an implementation fault from "
                         "vocabulary coverage: the two arms differ in nothing else.")
    a = ap.parse_args()

    from covalentformer_eval.baselines import rules, vocabulary
    from covalentformer_eval.baselines.ids import stable_query_id

    if not os.path.exists(a.vocab):
        print(f"BLOCKED: no vocabulary at {a.vocab}. Build it from the development partition first.")
        return 2
    vocab = vocabulary.TransformVocabulary.from_json(a.vocab)
    if a.strip_attach:
        from covalentformer_eval.baselines.vocabulary import Transform, TransformVocabulary
        vocab = TransformVocabulary(
            [Transform(before=t.before, after=t.after, attach="*", n_papers=t.n_papers,
                       n_pairs=t.n_pairs, papers=t.papers) for t in vocab],
            vocab.provenance)

    parents = pick_parents(a.n_parents)
    print(f"parents={len(parents)} heavy={min(p['heavy_atoms'] for p in parents)}-"
          f"{max(p['heavy_atoms'] for p in parents)} distinct_scaffolds="
          f"{len({p['scaffold'] for p in parents})} vocab_transforms={len(vocab)}")

    rows, agg = [], Counter()
    reason_counts = Counter()
    all_attempts = []
    inconsistent = 0
    for cond in ("random_edit", "frequent_edit"):
        for p in parents:
            app = vocab.applicable(p["smiles"])
            combos = sum(n for _, _, n in app)
            # `cond` names the METHOD (which prior), not the prompting condition. Passed as
            # `condition=` the call raised TypeError on the first parent, so this script had never
            # completed a run; the 12-15/20 figure it was meant to explain came from somewhere else.
            attempts = rules.generate(
                parent_smiles=p["smiles"], vocab=vocab, k=a.attempts,
                # FULL parent SMILES, not `[:24]`. The truncation was not cosmetic: query_id is
                # the parent's identity for accounting AND the seed material for the per-attempt
                # stream (`rules.generate`). Two parents sharing a 24-character prefix therefore
                # merged into one parent in the counts and drew from ONE shared random stream --
                # which is the correlation `rules.__doc__` forbids. It fired on this corpus: two
                # peptides share the prefix 'CC[C@H](C)[C@H](NC(=O)[C'.
                # A stable id from the WHOLE canonical molecule. Was p["smiles"][:24], which
                # merged two prefix-sharing peptides into one parent and one random stream; then
                # the full SMILES, which fixed the collision but left identity and seed coupled.
                method=cond, condition="direct", seed=0,
                query_id=stable_query_id(p["smiles"]),
            )
            all_attempts.extend(attempts)
            st = Counter(x.status for x in attempts)
            # The diagnostic: a no_match attempt in a parent that HAS applicable transforms means
            # eligibility and execution disagree.
            bad = sum(1 for x in attempts
                      if x.status == "no_match" and x.n_applicable_transforms > 0)
            inconsistent += bad
            # WHY an attempt failed decides whether the number is ours or the vocabulary's.
            # Without this breakdown "no_match" is a single opaque count and the verdict rests on
            # an inference rather than on evidence.
            for x in attempts:
                if x.status != "ok":
                    reason_counts[f"{cond}:{x.status}:{(x.note or 'unrecorded').split(':')[0]}"] += 1
            for k, v in st.items():
                agg[f"{cond}:{k}"] += v
            rows.append({"condition": cond, "smiles": p["smiles"],
                         "heavy_atoms": p["heavy_atoms"], "size_band": p["size_band"],
                         "n_applicable": len(app), "n_site_combos": combos,
                         "status": dict(st), "inconsistent_no_match": bad,
                         "uncovered_no_match": sum(
                             1 for x in attempts
                             if x.no_match_kind == rules.NO_MATCH_UNCOVERED)})

    n_obs = len(parents) * a.attempts

    # THE ACCOUNTING IS DELEGATED, and that is the fix.
    #
    # This script used to keep its own `zero_applicable` counter and increment it inside the
    # `for cond in (...)` loop, so a parent the vocabulary cannot touch was counted once per
    # METHOD. The doubled total was then published as `parents_with_zero_applicable` -- a count
    # of method ROWS wearing the name of a count of PARENTS, and read against a denominator of
    # parents. The full-build artifact said 2 uncovered parents where the rows hold 1; the
    # reduced artifact said 4 where they hold 2.
    #
    # `rules.account_attempts` counts parents by distinct parent and attempts by attempt, and
    # every number it emits carries its unit and its denominator.
    acct = rules.account_attempts(all_attempts, parent_key=lambda x: x.query_id)

    # Medians are over DISTINCT PARENTS. Taken over `rows` they ran over parent x method, which
    # lists every parent twice; n_applicable does not depend on the method, so the value happened
    # to survive the duplication -- but a statistic whose denominator is wrong by construction is
    # one edit away from being wrong in value too.
    per_parent_app = sorted({r["smiles"]: r["n_applicable"] for r in rows}.values())
    per_parent_combos = sorted({r["smiles"]: r["n_site_combos"] for r in rows}.values())

    summary = {
        "date": "2026-12-24",
        "n_parents": len(parents), "attempts_per_parent": a.attempts,
        "vocab_transforms": len(vocab), "vocab_path": a.vocab,
        "accounting": acct.as_dict(),
        # `parents_with_zero_applicable` is DELIBERATELY ABSENT. It named a method-row count and
        # was double what it claimed; a consumer reading it must fail loudly rather than quietly
        # read the old meaning out of a new file.
        "superseded_keys": {
            "parents_with_zero_applicable": (
                "REMOVED 2026-12-24: counted (parent x method) rows, not parents, so it was "
                "exactly n_methods times too large. Use "
                "accounting.counts.uncovered_parents (unit: parents) for the parent count and "
                "accounting.counts.uncovered_attempts (unit: attempts) for the attempt count."
            ),
        },
        "median_applicable": per_parent_app[len(per_parent_app) // 2],
        "median_site_combos": per_parent_combos[len(per_parent_combos) // 2],
        "status_counts": dict(agg),
        "failure_reasons": dict(reason_counts),
        "attach_stripped": bool(a.strip_attach),
        "ok_rate": {c: agg[f"{c}:ok"] / n_obs for c in ("random_edit", "frequent_edit")},
        "inconsistent_no_match": inconsistent,
        "uncovered_no_match": acct.uncovered_attempts,
        "verdict": (
            "IMPLEMENTATION DEFECT: attempts returned no_match while applicable transforms existed."
            if inconsistent else
            "COVERAGE: eligibility and execution agree; any no_match traces to a parent with no "
            "compatible site, which is vocabulary coverage rather than a bug."
        ),
        "caveat": ("Sampling was left exactly as the baselines ship. No resampling, reordering or "
                   "retrospective selection; every scheduled attempt is counted whatever it returned."
                   + (" ATTACH STRIPPED: this arm reproduces the pre-fix serialiser and is a "
                      "diagnostic control, not the baselines' shipped behaviour."
                      if a.strip_attach else "")),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"summary": summary, "per_parent": rows}, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
