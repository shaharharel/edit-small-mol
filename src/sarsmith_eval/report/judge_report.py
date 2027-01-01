"""Bounded blinded judge reporting. Preserve raw categorical ratings separately."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.covalentformer.v9_3_1.paper_clustered_uncertainty import (
    clustered_ci_columns,
)

PLAN = ["J1", "J2", "J3", "H", "S", "alternative"]
PRODUCT = ["J4", "J5"]
DIM = PLAN + PRODUCT


def load(path):
    return json.loads(path.read_text())


def aggregate(links, candidates, ratings):
    plans = []
    products = []
    for token, key in links.items():
        a = ratings.get("independent", {}).get(token)
        b = ratings.get("reference", {}).get(token)
        item = candidates[token]
        common = {
            "id": token,
            "model": key["model"],
            "query": key["query"],
            "paper": key["paper"],
            "kind": key["kind"],
            "group": str(key["group"]),
            "plan": key["plan"],
            "hypothesis_index": key.get("hypothesis_index"),
        }
        scores = (
            {
                "H": b["H"],
                "S": b["S"],
                "alternative": b["alternative"],
                "reference": b["reference"],
                "reference_reason": b["reason"],
            }
            if b
            else {}
        )
        if a:
            scores.update(J1=a["J1"], J2=a["J2"], J3=a["J3"], reason=a["reason"])
        plans.append(dict(**common, **scores))
        for idx, y in enumerate(item["products"]):
            p = a["products"][idx] if a else {}
            products.append(
                dict(
                    **common,
                    product_index=idx,
                    smiles=y,
                    attempt=key["attempts"][idx] if "attempts" in key else None,
                    **p,
                )
            )
    return pd.DataFrame(plans), pd.DataFrame(products)


def numeric(t, cols):
    t = t.copy()
    for c in cols:
        t[c] = pd.to_numeric(t[c], errors="coerce") if c in t else np.nan
    return t


def compare(plans, products):
    p = numeric(plans, PLAN)
    z = numeric(products, PRODUCT)
    tab = p.merge(z.groupby("id")[PRODUCT].mean().reset_index(), on="id")
    q = (
        tab[tab.kind == "candidate"]
        .groupby(["model", "query", "paper"])[DIM]
        .mean()
        .reset_index()
    )
    summary = []
    for m, sub in q.groupby("model"):
        for metric in DIM:
            base = products if metric in PRODUCT else plans
            raw = base[(base.model == m) & (base.kind == "candidate")]
            values = raw.get(metric, pd.Series(index=raw.index, dtype="object"))
            ok = sub[metric].notna()
            summary.append(
                {
                    "model": m,
                    "metric": metric,
                    "unit": "product" if metric in PRODUCT else "plan",
                    "units": len(raw),
                    "scored": int(pd.to_numeric(values, errors="coerce").notna().sum()),
                    "IE": int((values == "IE").sum()),
                    "NA": int((values == "NA").sum()),
                    "missing": int(values.isna().sum()),
                    "queries": int(ok.sum()),
                    "papers": sub[ok].paper.nunique(),
                    "query_mean": sub[metric].mean(),
                }
            )
    stats = []
    for left, right in itertools.combinations(sorted(q.model.unique()), 2):
        pair = q[q.model == left].merge(
            q[q.model == right], on=["query", "paper"], suffixes=("_x", "_y")
        )
        for col in DIM:
            v = pair[col + "_x"] - pair[col + "_y"]
            mask = v.notna()
            papers = pair[mask].paper
            if papers.nunique() < 2:
                continue
            d, lo, hi = clustered_ci_columns(
                papers.tolist(), v[mask].to_numpy()[:, None], n_boot=10000
            )[0]
            stats.append(
                {
                    "first": left,
                    "second": right,
                    "metric": col,
                    "queries": int(mask.sum()),
                    "papers": papers.nunique(),
                    "difference": d,
                    "lower": lo,
                    "upper": hi,
                    "exploratory": True,
                }
            )
    controls = tab[~tab.kind.isin(["candidate", "repeat"])]
    positive = controls[controls.kind == "published"].set_index("group")
    disc = []
    for label, g in controls.groupby("kind"):
        for c in DIM:
            y = g.set_index("group")[c]
            delta = (positive[c] - y).dropna()
            disc.append(
                {
                    "kind": label,
                    "metric": c,
                    "control_n": y.count(),
                    "control_mean": y.mean(),
                    "matched_n": len(delta),
                    "published_minus_control": delta.mean(),
                    "published_higher": int((delta > 0).sum()),
                    "ties": int((delta == 0).sum()),
                    "published_lower": int((delta < 0).sum()),
                }
            )
    consistency = []
    for label in ["repeat", "duplicate"]:
        for c in DIM:
            src = z if c in PRODUCT else p
            src = src.copy()
            src["position"] = src.get("product_index", 0)
            a = src[src.kind == label].copy()
            if label == "repeat":
                a["id"] = a["group"]
            match = "group" if label == "duplicate" else "id"
            b = src[src.kind == ("published" if label == "duplicate" else "candidate")]
            a = a.merge(
                b, on=[match, "position"], suffixes=("_a", "_b"), validate="one_to_one"
            )
            d = (a[c + "_a"] - a[c + "_b"]).abs().dropna()
            consistency.append(
                {
                    "kind": label,
                    "metric": c,
                    "units": len(a),
                    "matched_n": len(d),
                    "exact": (d == 0).mean(),
                    "within_one": (d <= 1).mean(),
                    "MAE": d.mean(),
                }
            )
    return {
        "Summary": pd.DataFrame(summary),
        "Per query": q,
        "Paired": pd.DataFrame(stats),
        "Controls": pd.DataFrame(disc),
        "Repeatability": pd.DataFrame(consistency),
    }


def project(cost):
    # Extrapolation at the pilot mixture. Requested products are counted separately.
    # All 19 minus A1/F1. Continuous A2,A4,B1,B2,F4; all others assumed 10 x 2.
    rows = []
    factors = {
        "one hierarchical": (1, 0),
        "one continuous": (0, 1),
        "five mixed (3H 2C)": (3, 2),
        "17 reasoning (12H 5C)": (12, 5),
    }
    for scenario, (h, c) in factors.items():
        for n in [100, 308, 520]:
            plans = (10 * h + 20 * c) * n
            products = 20 * (h + c) * n
            row = {
                "scenario": scenario,
                "queries": n,
                "plans": plans,
                "products": products,
            }
            for col in [
                "seconds",
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_output_tokens",
            ]:
                # Two passes at the observed mean batch occupancy.
                row[col] = (
                    sum(g[col].sum() / g.plans.sum() for _, g in cost.groupby("stage"))
                    * plans
                )
            row["agent_hours"] = row.pop("seconds") / 3600
            rows.append(row)
    return pd.DataFrame(rows)


def report(folder):
    folder = Path(folder)
    m = load(folder / "assignment.json")
    links = m["key"]
    cases = {c["id"]: c for b in m["batches"] for c in b}
    ratings = {}
    usage = []
    for stage in ["independent", "reference"]:
        result = {}
        for f in sorted((folder / stage).glob("*.json")):
            d = load(f)
            if d["stage"] != stage:
                raise ValueError("wrong stage")
            for item in d.get("rows", []):
                if item["id"] in result:
                    raise ValueError("duplicate rating")
                result[item["id"]] = item
            products = sum(len(z["products"]) for z in m["batches"][d["batch"]])
            usage.append(
                dict(
                    stage=stage,
                    batch=d["batch"],
                    error=d.get("error"),
                    plans=d["plans"],
                    products=products,
                    seconds=d["seconds"],
                    **{
                        key: sum(u.get(key, 0) for u in d["usage"])
                        for key in [
                            "input_tokens",
                            "cached_input_tokens",
                            "output_tokens",
                            "reasoning_output_tokens",
                        ]
                    },
                )
            )
        ratings[stage] = result
    plans, products = aggregate(links, cases, ratings)
    tables = compare(plans, products)
    cost = pd.DataFrame(usage)
    q = []
    for f in (
        list(folder.glob("*-quota.json"))
        + list(folder.glob("pre.json"))
        + list(folder.glob("post.json"))
    ):
        z = load(f)
        q.append(dict(snapshot=f.stem, time=z["time"], **z["window"]))
    tables.update(
        {
            "Panel": pd.DataFrame(m["panel"]),
            "Plans": plans,
            "Products": products,
            "Usage": cost,
            "Subscription": pd.DataFrame(q).sort_values("time"),
        }
    )
    if all(len(v) == len(cases) for v in ratings.values()):
        tables["Extrapolation"] = project(cost)
    tables["Readme"] = pd.DataFrame(
        {
            "scope": [
                "Exploratory blinded validation pilot. Scores are not verified biological activity or scientific ground truth.",
                "Ordinal 0–4. IE is insufficient evidence. NA is not applicable. Neither contributes to numerical means.",
                "Each selected hypothesis is unique by draw within a method and query. One strategy draw per selected hypothesis.",
                "J1–J3 scored once per plan. J4–J5 average products within plans first. Equal weight per query. No product-independent inferences.",
                "Reference agreement selects a single paired annotation. Alternative merit is conditional on a different rationale.",
                "Controls come from five groups. Distinct published alternatives use a different paired comparison target. Do not fold controls into scores.",
                "Paired intervals use 10,000 publication-clustered resamples, matched observed queries, no multiplicity adjustment. Exploratory only.",
                "Cached tokens are included in input, reasoning in output. Runtime is summed worker seconds, not elapsed parallel time.",
                "Account snapshots overlap other users of the subscription. No isolated per-call cost or direct monetary charge is inferred.",
                "Forecast uses observed time and tokens per plan in this mixed pilot. Product count, context, parallelism and subscription limits can change realized costs.",
                "Extrapolations assume five continuous arms with 20 plans and twelve hierarchical arms with 10 plans. No larger runs authorized.",
                "Agent sees edited structures, strategy and objective. Model and publication labels and recovery withheld. Different product counts could suggest generation structure.",
            ]
        }
    )
    tmp = folder / "Judge.partial.xlsx"
    with pd.ExcelWriter(
        tmp,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_urls": False, "strings_to_formulas": False}
        },
    ) as w:
        head = w.book.add_format(
            {"bg_color": "#1F4158", "font_color": "white", "bold": True}
        )
        wrap = w.book.add_format({"text_wrap": True, "valign": "vcenter"})
        for name, t in tables.items():
            t.to_csv(folder / (name + ".csv"), index=False)
            t.to_excel(w, index=False, sheet_name=name)
            sheet = w.sheets[name]
            sheet.freeze_panes(1, 2 if len(t.columns) > 1 else 0)
            sheet.hide_gridlines(2)
            sheet.set_row(0, 22)
            for i, c in enumerate(t.columns):
                sheet.write(0, i, c, head)
                islong = c in {"scope", "reason", "reference_reason", "evidence"}
                sheet.set_column(
                    i,
                    i,
                    (100 if c == "scope" else 48) if islong else max(14, len(c) + 3),
                    wrap if islong else None,
                )
            if name in ["Products", "Plans", "Readme"]:
                sheet.set_default_row(64)
            if len(t) and len(t.columns):
                sheet.autofilter(0, 0, len(t), len(t.columns) - 1)
    tmp.replace(folder / "Judge.xlsx")
    if all(len(v) == len(cases) for v in ratings.values()):
        human_packet(folder, m)
        evidence = [
            folder / "assignment.json",
            *sorted(folder.glob("*-sealed.json")),
            *sorted(folder.glob("independent/*.png")),
            *sorted(folder.glob("independent/*.json")),
            *sorted(folder.glob("reference/*.json")),
            folder / "BlindedReview.zip",
        ]
        hashes = {
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in evidence
        }
        tmp = folder / "integrity.tmp"
        tmp.write_text(json.dumps(hashes, indent=2) + "\n")
        tmp.replace(folder / "integrity.json")
    return tables["Summary"]


def human_packet(folder, manifest):
    """Export only blinded items and blank ratings to a shareable archive."""
    import csv
    import io
    from html import escape
    from zipfile import ZIP_DEFLATED, ZipFile

    anchors = load(Path(__file__).with_name("anchors.json"))
    from .judge import ANCHORS, J

    assert all(ANCHORS[k] == v for k, v in anchors.items())
    html = [
        '<!doctype html><meta charset="utf-8"><title>Blinded medicinal chemistry assessment</title>',
        "<style>body{font:16px system-ui;max-width:1200px;margin:auto;color:#163653}img{width:100%}section{break-before:page}article{border-top:1px solid #b4bbb7;padding:8px}code{overflow-wrap:anywhere}h1,h2{color:#17665e}</style>",
        "<h1>Blinded medicinal chemistry assessment</h1>",
        "<p>Score 0 to 4. IE means insufficient evidence and NA means not applicable. Rate J1–J3 once before looking at the products. Score J4 and J5 once per product. Record a concise rationale and specific structural evidence. Never infer measured activity from a structure. Parent highlights combine differences across products. Maximum common substructure alignment can be ambiguous.</p>",
    ]
    for idx, k in enumerate(J, 1):
        html.append(
            f'<h3>J{idx} · {escape(k)}</h3><ol start="0">'
            + "".join(f"<li>{escape(a)}</li>" for a in ANCHORS[k])
            + "</ol>"
        )
    blank = io.StringIO()
    writer = csv.writer(blank)
    writer.writerow(
        [
            "item",
            "product",
            "J1",
            "J2",
            "J3",
            "reason",
            "J4",
            "J5",
            "structural evidence",
        ]
    )
    temp = folder / "BlindedReview.tmp"
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as out:
        for i, batch in enumerate(manifest["batches"]):
            page = folder / "independent" / f"{i:03d}.png"
            if not page.is_file():
                continue
            out.write(page, page.name)
            html.append(f"<section><h2>Batch {i + 1}</h2>")
            for row in batch:
                html.append(
                    "<article><b>"
                    + row["id"]
                    + "</b> · "
                    + escape(row["objective"])
                    + "<p>Parent <code>"
                    + escape(row["parent"])
                    + "</code></p><p>Hypothesis · "
                    + escape(row["H"])
                    + "</p><p>Strategy · "
                    + escape(row["S"])
                    + "</p></article>"
                )
                writer.writerow([row["id"], "plan"] + [""] * 7)
            html.append(
                '<details><summary>Open after recording plan scores</summary><img src="'
                + page.name
                + '">'
            )
            for row in batch:
                for j, y in enumerate(row["products"], 1):
                    html.append(
                        "<p>"
                        + row["id"]
                        + f" · product {j} <code>"
                        + escape(y or "not extracted")
                        + "</code></p>"
                    )
                    writer.writerow([row["id"], j] + [""] * 7)
            html.append("</details></section>")
        out.writestr(
            "Instructions.txt",
            """Blinded validation review

Each of two medicinal chemists reviews an independent copy without discussing cases.
Open Review.html offline and enter the scores in Ratings.csv. Use the anchors in the
form and preserve IE and NA as distinct responses. Lock J1 to J3 before viewing the
products. Record structural evidence separately for each product. Do not consult
published answers or try to identify the generating model.

After both forms have been locked, an adjudicator reviews any difference of two or
more points, any IE or NA disagreement and any disputed molecular execution.
Keep both original forms. Calculate per-dimension ordinal weighted kappa, mean absolute
difference and agreement on abstentions before adjudication. Compare agent scores
against each chemist and the consensus, keeping calibration controls separate.
Use publication-level resampling and report the number of contributing publications.
Investigate recurrent failures before scaling. This pilot cannot establish activity.
""",
        )
        out.writestr("Review.html", "".join(html))
        out.writestr("Ratings.csv", blank.getvalue())
    temp.replace(folder / "BlindedReview.zip")
