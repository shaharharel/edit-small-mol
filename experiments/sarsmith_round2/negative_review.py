"""Outcomes hidden in the reviewer copy. Separate ledger contains direction and reason."""

import json, html, sys, random
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw
from sarsmith_model.round2 import SEED
from pairs import queries


def svg(x, motif):
    m = Chem.MolFromSmiles(x)
    hl = (
        sorted({a for hit in m.GetSubstructMatches(queries[motif]) for a in hit})
        if motif
        else []
    )
    drawer = Draw.MolDraw2DSVG(430, 240)
    drawer.DrawMolecule(m, highlightAtoms=hl)
    drawer.FinishDrawing()
    return drawer.GetDrawingText().split("?>")[-1]


o = Path(sys.argv[1])
p = pd.read_json(o / "v3/pairs.jsonl", lines=True).fillna("")
rng = random.Random(SEED)
for mode in ["C1", "C2"]:
    t = p[p["mode"] == mode].drop_duplicates(["anchor", "wrong"])

    def select(u, n):
        z = u.sample(frac=1, random_state=SEED).copy()
        z["order"] = z.groupby("paper").cumcount()
        return z.sort_values("order").head(n)

    a = select(t[t.reason == "accepted"], 20)
    b = select(
        t[(t.reason != "accepted") & (t.reason != "duplicate") & (t.wrong != "")], 10
    )
    u = pd.concat([a, b]).sample(frac=1, random_state=SEED)
    print(mode, len(a), len(b), a.paper.nunique())
    key = []
    blind = []
    for i, r in enumerate(u.to_dict("records")):
        flipped = rng.choice([False, True])
        r["case"] = i + 1
        r["original"] = "B" if flipped else "A"
        key.append(r)
        blind.append(
            dict(
                case=i + 1,
                parent=r["X"],
                product=r["Y"],
                objective=r["G"],
                hypothesis=r["H"],
                A=r["wrong"] if flipped else r["S"],
                B=r["S"] if flipped else r["wrong"],
                verdict="",
                rationale="",
            )
        )
    pd.DataFrame(key).to_csv(o / "v3" / (mode + "_answers.csv"), index=False)
    pd.DataFrame(blind).to_csv(o / "v3" / (mode + "_blind.csv"), index=False)
    for show in (True, False):
        blocks = [
            "<meta charset=utf-8><style>body{font:16px/1.45 system-ui;background:#f2f5f9;color:#132739;margin:4%}section{background:white;padding:1em;margin:2em 0;break-inside:avoid}p{overflow-wrap:anywhere}svg{max-width:48%;height:auto}</style><h1>"
            + mode
            + " · training only</h1><p>Judge each statement against the observed transformation. Allow both, neither or insufficient evidence. No inference of efficacy.</p>"
        ]
        for row, r in zip(blind, key):
            feature = r["feature"] if show and r["feature"] else None
            blocks.append(
                "<section><h2>Case "
                + str(row["case"])
                + "</h2>"
                + svg(r["X"], feature)
                + svg(r["Y"], feature)
            )
            for k, v in row.items():
                if k not in ("case", "verdict", "rationale") and v:
                    blocks.append(
                        "<p><strong>" + k + "</strong> " + html.escape(v) + "</p>"
                    )
            if show:
                blocks.append(
                    "<p>"
                    + html.escape(
                        json.dumps(
                            {
                                k: r.get(k)
                                for k in [
                                    "original",
                                    "anchor",
                                    "paper",
                                    "episode_uid",
                                    "donor",
                                    "reason",
                                    "feature",
                                    "x",
                                    "y",
                                    "absent",
                                    "similarity",
                                    "heldout",
                                ]
                            }
                        )
                    )
                    + "</p>"
                )
            blocks.append("</section>")
        (o / "v3" / (mode + ("_key" if show else "_blind") + ".html")).write_text(
            "".join(blocks)
        )

audit = []
from difflib import SequenceMatcher

for (mode, reserved), sub in p[p.reason == "accepted"].groupby(["mode", "heldout"]):
    diff = [SequenceMatcher(None, r.S, r.wrong).ratio() for r in sub.itertuples()]
    audit.append(
        dict(
            mode=mode,
            reserved_for_critic=reserved,
            candidates=len(sub),
            anchors=sub.anchor.nunique(),
            papers=sub.paper.nunique(),
            largest_paper_share=sub.paper.value_counts(normalize=True).max(),
            distinct_changed_strategy=sub.wrong.nunique(),
            median_length_ratio=(sub.wrong.str.len() / sub.S.str.len()).median(),
            median_character_similarity=pd.Series(diff).median(),
            median_morgan=pd.to_numeric(sub.similarity, errors="coerce")
            .dropna()
            .median()
            if mode == "C2"
            else None,
        )
    )
pd.DataFrame(audit).to_csv(o / "v3/negative_bias.csv", index=False)
