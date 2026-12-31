"""Conservative existential contradictions. No site or atom mapping inference."""

import json, re, sys, functools
from pathlib import Path
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg
from sarsmith_model.round2 import code, norm

patterns = {
    "amide": "[NX3][CX3](=[OX1])",
    "ester": "[#6][OX2][CX3](=[OX1])[#6]",
    "ether": "[#6][OX2][#6]",
    "sulfonamide": "S(=O)(=O)N",
    "urea": "NC(=O)N",
    "carbamate": "OC(=O)N",
    "phenyl": "c1ccccc1",
    "pyridine": "n1ccccc1",
    "piperidine": "N1CCCCC1",
    "piperazine": "N1CCNCC1",
    "morpholine": "O1CCNCC1",
    "fluorine": "[#9]",
    "chlorine": "[#17]",
    "hydroxyl": "[OH1]",
    "methyl": "[CH3]",
    "methoxy": "O[CH3]",
    "nitrogen": "[#7]",
    "oxygen": "[#8]",
    "sulfur": "[#16]",
    "carbonyl": "[CX3]=O",
    "nitrile": "C#N",
    "benzyl": "[CH2]c1ccccc1",
    "alkyne": "C#C",
    "alkene": "C=C",
    "trifluoromethyl": "C(F)(F)F",
    "carboxylic acid": "C(=O)[OH1]",
}
patterns["bromine"] = "[#35]"
queries = {k: Chem.MolFromSmarts(s) for k, s in patterns.items()}
substitutes = [
    ["amide", "ester", "ether", "urea", "alkyne", "alkene", "sulfonamide", "carbamate"],
    ["phenyl", "pyridine", "piperidine", "piperazine", "morpholine"],
    ["fluorine", "chlorine", "bromine"],
    ["oxygen", "sulfur", "nitrogen"],
    [
        "hydroxyl",
        "methoxy",
        "methyl",
        "carbonyl",
        "nitrile",
        "trifluoromethyl",
        "benzyl",
        "carboxylic acid",
    ],
]
motif = re.compile(r"\b(" + "|".join(patterns) + r")\b", re.I)
verb = re.compile(
    r"\b(add|introduce|install|append|attach|put|insert|incorporate|include|keep|retain|preserve|hold|place|use|connect|link|join|combine|replace|substitute|exchange|swap|form|mask|carry|exchanging)\b",
    re.I,
)
uncertain = re.compile(
    r"\b(or|either|without|not|avoid|instead|remove|delete|lack|omit|vary|versus|whether|if|except|compare|different|alternative|replaceable)\b",
    re.I,
)
fpgen = fg.GetMorganGenerator(radius=2, fpSize=2048)


@functools.lru_cache(None)
def fp(x):
    return fpgen.GetFingerprint(Chem.MolFromSmiles(x))


@functools.lru_cache(None)
def count(x, k):
    return len(Chem.MolFromSmiles(x).GetSubstructMatches(queries[k]))


def role(s, m):
    before = s[: m.start()].lower()
    vs = list(verb.finditer(before))
    if (
        not vs
        or uncertain.search(
            s.replace("range of different amide groups", "range of amide groups")
        )
        or re.search(r"\b(from|on|at|of|off)\s+(?:the |a |an )?$", before)
    ):
        return
    v = vs[-1]
    tail = before[v.end() :]
    if v[0].lower() in ("exchange", "exchanging") and " for " in tail:
        return "introduce" if len(tail) < 80 and not re.search(r"[.;]", tail) else None
    if v[0].lower() == "mask" and not " as " in tail:
        return
    if v[0].lower() == "carry" and not " on " in tail:
        return
    if v[0].lower() in ("replace", "exchange", "swap", "substitute"):
        if not re.search(r"\b(with|by|to)\b", tail):
            return
    if len(tail) > 90 or re.search(r"[.;]|\bin place of\b", tail):
        return
    return (
        "retain"
        if v[0].lower() in ("keep", "retain", "preserve", "hold")
        else "introduce"
    )


def main(o):
    d = pd.read_parquet(o / "dataset/train.parquet")
    d = d[d.eligible & (d.S != "")]
    rows = d.to_dict("records")
    valid = {}
    witness = []
    ledger = []
    for r in rows:
        valid.setdefault((r["canonX"], r["canonY"]), set()).add(norm(r["S"]))

    def add(mode, r, reason, **kw):
        ledger.append(
            dict(
                mode=mode,
                anchor=r["pair_uid"],
                paper=r["paper_id"],
                reason=reason,
                **kw,
            )
        )

    for r in rows:
        s = r["S"]
        for m in motif.finditer(s):
            k = m[0].lower()
            action = role(s, m)
            x, y = [count(r[t], k) for t in ("canonX", "canonY")]
            if (
                not action
                or not y
                or (action == "introduce" and x)
                or (action == "retain" and not x)
            ):
                alt = next(
                    j
                    for j in next(group for group in substitutes if k in group)
                    if j != k
                )
                add(
                    "C1",
                    r,
                    "unclear assertion or edit",
                    feature=k,
                    x=x,
                    y=y,
                    wrong=s[: m.start()] + alt + s[m.end() :],
                )
                continue
            witness.append((r, k, action))
            if action == "retain":
                continue
            if len(re.findall(r"\b" + re.escape(k) + r"\b", s, re.I)) > 1:
                add("C1", r, "repeated motif cue", feature=k, x=x, y=y)
                continue
            for j in next(group for group in substitutes if k in group):
                if (
                    j == k
                    or j in s.lower()
                    or count(r["canonX"], j)
                    or count(r["canonY"], j)
                ):
                    continue
                if (j[0] in "aeiou") != (k[0] in "aeiou") and re.search(
                    r"\ban? $", s[: m.start()], re.I
                ):
                    continue
                wrong = s[: m.start()] + j + s[m.end() :]
                if norm(wrong) in valid[r["canonX"], r["canonY"]]:
                    continue
                add(
                    "C1",
                    r,
                    "accepted",
                    wrong=wrong,
                    feature=k,
                    x=x,
                    y=y,
                    absent=j,
                    rule=action,
                )
                break
            break
    for donor, k, action in witness:
        if action != "introduce":
            continue
        donors = fp(donor["canonX"])
        best = []
        for r in rows:
            if (
                r["episode_uid"] == donor["episode_uid"]
                or norm(donor["S"]) in valid[r["canonX"], r["canonY"]]
            ):
                continue
            if (code(r["paper_id"]) % 5 == 0) != (code(donor["paper_id"]) % 5 == 0):
                continue
            if not 0.5 <= len(r["S"]) / len(donor["S"]) <= 2:
                continue
            sim = DataStructs.TanimotoSimilarity(donors, fp(r["canonX"]))
            if sim < 0.45 and r["paper_id"] != donor["paper_id"]:
                continue
            best.append((sim, r["pair_uid"], r))
        for sim, _, r in sorted(best, reverse=True)[:40]:
            reason = "accepted"
            if count(r["canonY"], k) or count(r["canonX"], k):
                reason = "motif already present"
            elif sim < 0.4:
                reason = "remote parent"
            elif re.search(r"\b(?:[A-Z]{2,}\d+|\d+[a-z])\b", donor["S"]):
                reason = "possible identifier"
            add(
                "C2",
                r,
                reason,
                donor=donor["pair_uid"],
                wrong=donor["S"],
                similarity=sim,
                absent=k,
                rule=action,
            )
    lookup = {r["pair_uid"]: r for r in rows}
    seen = set()
    with (o / "pairs.jsonl").open("w") as f:
        for item in ledger:
            r = lookup[item["anchor"]]
            key = item["mode"], r["canonX"], r["canonY"], item.get("wrong")
            if item["reason"] == "accepted":
                if key in seen:
                    item["reason"] = "duplicate"
                seen.add(key)
            item.update({k: r[k] for k in ["X", "G", "H", "S", "Y", "episode_uid"]})
            item["heldout"] = code(item["paper"]) % 5 == 0
            print(json.dumps(item), file=f)
    print(pd.DataFrame(ledger).groupby(["mode", "reason", "heldout"]).size())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
