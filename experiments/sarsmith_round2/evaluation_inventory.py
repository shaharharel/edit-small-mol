"""Reconcile the metric dictionary with saved validation reports. No model calls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DOC = Path(__file__).resolve().parents[2] / "docs/EVALUATION_METRICS.md"
BY = ["model", "K"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory():
    rows = {}
    for line in DOC.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:]
        elif (
            line.startswith("| ")
            and line.count("|") == 6
            and not line.startswith("| Metric ")
        ):
            names, formula, denominator, source, tests = (
                cell.strip() for cell in line.strip("|").split("|")
            )
            for name in names.split():
                require(name not in rows, f"Duplicate dictionary entry {name}")
                rows[name] = {
                    "section": section,
                    "metric": name,
                    "definition": formula,
                    "scope": denominator,
                    "source": source,
                    "tests": tests,
                }
    return rows


def same(x, y, label):
    np.testing.assert_allclose(
        x.astype(float),
        y.astype(float),
        atol=1e-12,
        rtol=1e-12,
        equal_nan=True,
        err_msg=label,
    )


def verify_report(report, manifest, rows):
    summary = pd.read_csv(report / "summary.csv").set_index(BY).sort_index()
    metrics = list(summary.drop(columns=["queries", "publications", "cohort"]))
    require(
        not set(metrics) - rows.keys(),
        f"Missing dictionary entries {set(metrics) - rows.keys()}",
    )
    with (report / "queries.jsonl").open() as f:
        q = pd.DataFrame(json.loads(line) for line in f)
    require(not q.duplicated(BY + ["query"]).any(), "Duplicate query prefix")
    require(set(q.K) == set(manifest["k"]), "Prefix mismatch")
    groups = q.groupby(BY)
    require(groups.size().index.equals(summary.index), "Summary keys mismatch")
    same(summary.queries, groups.size(), "queries")
    same(summary.publications, groups.paper.nunique(), "publications")
    counts = groups[metrics].count()
    same(summary[metrics], groups[metrics].mean(), "summary")
    denom = pd.read_csv(report / "denominators.csv")
    require(not denom.duplicated(BY + ["metric"]).any(), "Repeated denominator")

    def matrix(key):
        return denom.pivot(index=BY, columns="metric", values=key).loc[
            summary.index, metrics
        ]

    same(counts, matrix("n"), "observed")
    same(summary[metrics], matrix("mean"), "denominator means")
    same(counts.rsub(summary.queries, axis=0), matrix("missing"), "missing")
    workbook = (
        pd.read_excel(report / "Evaluation.xlsx", sheet_name="Summary")
        .set_index(BY)
        .sort_index()
    )
    require(workbook.index.equals(summary.index), "Workbook keys mismatch")
    same(summary[metrics], workbook[metrics], "Workbook summary")
    for sheet in ["recovery", "generation", "reasoning"]:
        tab = pd.read_csv(report / (sheet + ".csv")).set_index(BY).sort_index()
        same(summary[tab.columns], tab, sheet)
        for name in set(tab) & set(metrics):
            rows[name]["output"] = sheet
    paired = pd.read_csv(report / "paired.csv")
    require(
        not paired.duplicated(["first", "second", "K", "metric"]).any(),
        "Repeated contrast",
    )
    same(paired.greater + paired.equal + paired.less, paired.n, "Paired counts")
    same(paired.left - paired.right, paired["diff"], "Paired differences")
    require(
        (paired.n <= paired.common).all() and set(paired.metric) <= set(metrics),
        "Paired coverage mismatch",
    )
    # Independently reconstruct all paired denominators, means and query hashes.
    blocks = {(model, k): g.set_index("query").sort_index() for (model, k), g in groups}
    for (a, b, k), sub in paired.groupby(["first", "second", "K"]):
        first, second = blocks[a, k], blocks[b, k]
        idx = first.index.intersection(second.index)
        cols = sub.metric.tolist()
        x = first.loc[idx, cols].to_numpy(float)
        y = second.loc[idx, cols].to_numpy(float)
        masks = np.isfinite(x) & np.isfinite(y)
        n = masks.sum(axis=0)
        same(n, sub.n, "paired observations")
        same(np.where(masks, x, 0).sum(axis=0) / n, sub.left, "left matched means")
        same(np.where(masks, y, 0).sum(axis=0) / n, sub.right, "right matched means")
        hashes = {}
        for mask, sha in zip(masks.T, sub.population_sha256):
            key = mask.tobytes()
            if key not in hashes:
                hashes[key] = hashlib.sha256(
                    json.dumps(idx[mask].tolist()).encode()
                ).hexdigest()
            require(hashes[key] == sha, "Matched population hash mismatch")
    attempt_fields = set()
    with (report / "attempts.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            attempt_fields.update(k for k, v in record.items() if v is not None)
    for name in metrics:
        c = counts[name]
        rows[name].update(
            status="Reported" if c.sum() else "Unavailable",
            model_prefixes=int((c > 0).sum()),
            query_prefixes=int(c.sum()),
            paired_rows=int((paired.metric == name).sum()),
        )
    for name, r in rows.items():
        if "status" in r or r["source"] == "J":
            continue
        if r["source"] == "X":
            file = "cross_publication.json"
            found = (report / file).is_file() and any(
                name in z for z in json.loads((report / file).read_text())
            )
        elif "attempts.jsonl" in r["scope"]:
            file = "attempts.jsonl"
            found = name in attempt_fields
        else:
            file = "queries.jsonl"
            found = name in q and q[name].notna().any()
        r.update(output=file, status="Detail only" if found else "Unavailable")
    if rows["hit_S"]["status"] == "Unavailable":
        rows["recovered_S"]["status"] = "Unavailable"
    for name in ["hit_S", "recall_S", "training_novelty", "peak_bytes"]:
        if rows[name]["status"] == "Unavailable":
            rows[name]["output"] = "queries.jsonl"
    return {
        "metrics": len(metrics),
        "model_prefixes": len(summary),
        "query_prefixes": len(q),
        "denominators": len(denom),
        "paired_rows": len(paired),
    }, denom


def pilot(folder, rows):
    def read(name):
        return pd.read_csv(folder / (name + ".csv"))

    usage = read("Usage")
    summary = read("Summary")
    require(len(usage) == 74 and not usage.error.notna().any(), "Incomplete pilot")
    for stage in ("independent", "reference"):
        seal = json.loads((folder / (stage + "-sealed.json")).read_text())["hashes"]
        require(len(seal) == 37, "Unsealed batches")
        for file, sha in seal.items():
            p = folder / stage / file
            require(
                hashlib.sha256(p.read_bytes()).hexdigest() == sha,
                "Changed batch " + file,
            )
            record = json.loads(p.read_text())
            u = usage[(usage.stage == stage) & (usage.batch == record["batch"])].iloc[0]
            for key in [
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_output_tokens",
            ]:
                require(
                    sum(z.get(key, 0) for z in record["usage"]) == u[key],
                    "Token mismatch",
                )
    for name, r in rows.items():
        if r["source"] == "J":
            sub = summary[summary.metric == name]
            require(len(sub) == 4, "Missing judge metric " + name)
            r.update(
                output="pilot/Summary.csv",
                status="Pilot only",
                scored_units=int(sub.scored.sum()),
            )
    stats = usage.drop(columns=["batch", "error"]).groupby("stage").sum().reset_index()
    projection = read("Extrapolation")
    same(
        projection.agent_hours,
        projection.plans * usage.seconds.sum() / 286 / 3600,
        "Projection",
    )
    return {
        "Judge summary": summary,
        "Usage": stats,
        "Forecast": projection,
        "Controls": read("Controls"),
        "Repeatability": read("Repeatability"),
        "Subscription": read("Subscription"),
    }


def run(base):
    report = base / "full"
    raw = (report / "manifest.json").read_bytes()
    m = json.loads(raw)
    require(
        m["references"] == 308 and m["papers"] == 112,
        "Only the validation snapshot is supported",
    )
    original = (base / "validation.jsonl").read_bytes()
    require(
        hashlib.sha256(original).hexdigest()
        == m["reference_sha256"]
        == "8dcde52caa401074f67dcab968bce9dbee7631dd10cc6aacdc93729f3ca356c0",
        "Unexpected validation manifest",
    )
    rendered = (report / "references.jsonl").read_bytes()
    normalized = {r["query_id"]: r for r in map(json.loads, rendered.splitlines())}
    require(
        len(normalized) == 308
        and hashlib.sha256(
            json.dumps(
                normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest()
        in {
            "4d41a757ca2b131c9e6fcc106d15daa7396fe1763e7285f511e6e7566ffd36c9",
            "bd063881caaed68e6ec872cbac02b06d2014427e3a552cd57ce29bf5b616eaf2",
        },
        "Unexpected normalized cohort",
    )
    rows = inventory()
    totals, denom = verify_report(report, m, rows)
    tabs = pilot(base / "pilot", rows)
    require(
        raw == (report / "manifest.json").read_bytes(),
        "Refresh changed while reconciling. Retry on a stable snapshot.",
    )
    catalog = pd.DataFrame(rows.values())
    labels = {
        "git": m["git"],
        "version": m["version"],
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "reference_sha256": m["reference_sha256"],
        "normalized_file_sha256": hashlib.sha256(rendered).hexdigest(),
        "dictionary_sha256": hashlib.sha256(DOC.read_bytes()).hexdigest(),
        **totals,
        "warnings": " ".join(m["warnings"]),
        "tests": "T metrics, A maxtan, U unified_evaluation, J blinded_judge, R reconciliation only. See docs/EVALUATION_METRICS.md.",
        "counts": "Query-prefix counts include repeated K values. Scored judge units exclude controls and abstentions.",
        "costs": "Cached input and reasoning output are subsets. Forecast uses measured per-plan consumption. Subscription snapshots are account-wide.",
    }
    tables = {
        "Metrics": catalog,
        "Verification": pd.DataFrame(labels.items(), columns=["field", "value"]),
        "Denominators": denom,
        **tabs,
    }
    stem = base / "MetricInventory"
    temp = stem.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(
        temp,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_formulas": False, "strings_to_urls": False}
        },
    ) as w:
        head = w.book.add_format(
            {"bold": True, "bg_color": "#1B4056", "font_color": "white"}
        )
        wrap = w.book.add_format({"text_wrap": True, "valign": "vcenter"})
        for name, table in tables.items():
            table.to_excel(w, sheet_name=name, index=False)
            ws = w.sheets[name]
            ws.hide_gridlines(2)
            ws.freeze_panes(1, 2 if name == "Metrics" else 1)
            ws.autofilter(0, 0, len(table), len(table.columns) - 1)
            if name in ("Metrics", "Verification"):
                ws.set_default_row(55)
            for i, c in enumerate(table.columns):
                ws.write(0, i, c, head)
                width = {
                    "section": 27,
                    "metric": 38,
                    "definition": 58,
                    "scope": 37,
                    "field": 26,
                    "value": 95,
                    "output": 23,
                    "scenario": 30,
                }.get(c, max(16, len(c) + 3))
                ws.set_column(
                    i, i, width, wrap if name in ("Metrics", "Verification") else None
                )
    temp.replace(stem.with_suffix(".xlsx"))
    catalog.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".json").write_text(
        json.dumps(
            {
                k: json.loads(v.to_json(orient="records", double_precision=15))
                for k, v in tables.items()
                if k != "Denominators"
            },
            indent=2,
        )
        + "\n"
    )
    print(totals, catalog.status.value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
