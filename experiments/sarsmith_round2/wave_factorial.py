"""Read-only 2x2 analysis. Only verified qualification outputs enter generation comparisons."""

import json, os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

arms = ("A2", "A3", "A4", "A5")
pairs = (("A4", "A2"), ("A5", "A3"), ("A3", "A2"), ("A5", "A4"))
purposes = dict(
    joint="Joint M3-R control",
    do10="LoRA dropout 0.10",
    h025="M5-H 744",
    h050="M5-H 1488",
    r010="M3-R 10%",
    r025="M3-R 25%",
    r050="M3-R 50%",
    teacher="M3-M teacher-forced intervention",
)


def held(w):
    out = []
    for line in (w / "queue-audit.txt").read_text().splitlines():
        if "|(JobHeldUser)|" not in line:
            continue
        job, name, state, start, why, dep, priority, parts = line.split("|")
        purpose = purposes.get(
            name.removeprefix("sar_"), name.replace("s12_", "").replace("_", " shard ")
        )
        out.append(
            dict(
                job=job,
                name=name,
                purpose=purpose,
                dependency=dep,
                hold=why,
                priority=priority,
                disposition="Suspended, preserve"
                if "DrugAssist" in name
                else "Superseded",
                automatic_release="No Slurm release",
            )
        )
    return pd.DataFrame(out)


def curves(w, arm):
    path = w / (arm + ".metrics.jsonl")
    log = (
        [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    )
    updates = {}
    vals = {}
    cost = 0
    for e in log:
        event = e["event"]
        if event == "resume":
            updates = {i: r for i, r in updates.items() if i <= e["step"]}
            vals = {i: r for i, r in vals.items() if i <= e["step"]}
        if event == "train":
            updates[e["step"]] = e
            cost += e["seconds"]
        if event == "evaluation":
            v = e["common"]
            assert (v["queries"], v["records"]) == (308, 1124)
            cost += v["seconds"] + e["diagnostic"]["seconds"]
            vals[e["step"]] = (e, cost)
        if event == "extended":
            cost += e["objective"]["seconds"] + e["absent"]["seconds"]
    rows = []
    counts = dict.fromkeys("HSYFE", 0)
    for i in range(max(vals, default=-1) + 1):
        if i:
            if i not in updates:
                break  # never fabricate exposure from a partial history
            for k in counts:
                counts[k] += updates[i]["counts"].get(k, 0)
        if i not in vals:
            continue
        e, cost = vals[i]
        v = e["common"]
        f = e["diagnostic"]
        rows.append(
            dict(
                arm=arm,
                step=i,
                epoch=e["epoch"],
                supervised=sum(counts.values()),
                content=sum(counts[k] for k in "HSY"),
                **{"tokens_" + k: n for k, n in counts.items()},
                query_y=v["query_y"],
                fixed_y=f["query_y"],
                gap=e["gap"],
                compute_h=cost / 3600,
                **{"loss_" + k: a for k, a in v["loss"].items()},
            )
        )
    return rows


def matches(curve):
    out = []
    for l, r in pairs:
        a, b = [curve[curve.arm == i] for i in (l, r)]
        if a.empty or b.empty:
            continue
        for x in ("step", "supervised", "content", "tokens_Y"):
            for z in sorted(
                set(a[x]) & set(b[x]) if x == "step" else set(a[x]) | set(b[x])
            ):
                if z > min(a[x].max(), b[x].max()):
                    continue
                row = dict(left=l, right=r, axis=x, budget=z)
                for t, d in ((l, a), (r, b)):
                    row[t + "_observed"] = z in set(d[x])
                    for col in [
                        "step",
                        "query_y",
                        "compute_h",
                        "gap",
                        "loss_H",
                        "loss_S",
                        "loss_Y",
                    ]:
                        row[t + "_" + col] = np.interp(z, d[x], d[col])
                row["delta_query_y"] = row[l + "_query_y"] - row[r + "_query_y"]
                out.append(row)
    return pd.DataFrame(out)


def score_qualified(paths, expected, arm, checkpoint, tokenizer):
    from experiments.sarsmith_round2.infer import qualify
    from validation_score import references, score

    summary, passed = qualify(paths, expected, arm, checkpoint, tokenizer, k=20)
    if not passed:
        raise ValueError("qualification failed: " + summary.to_string())
    refs = references()
    assert set(refs) == {r["query_id"] for r in expected}
    rows = []
    for path in paths:
        doc = json.loads(Path(path).read_text())
        q = doc["query_id"]
        rows.extend(
            dict(r, checkpoint=checkpoint)
            for r in score(doc["model"], q, doc, refs[q], extended=True)
        )
    return pd.DataFrame(rows)


def paired(frame, panel, contrasts=pairs):
    from paper_clustered_uncertainty import clustered_ci_columns

    out = []
    for k in (1, 2, 5, 10, 20):
        for a, b in contrasts:
            x, y = [
                frame[(frame.model == m) & (frame.K == k)]
                .set_index("query")
                .sort_index()
                for m in (a, b)
            ]
            if x.empty or y.empty:
                continue
            for z in (x, y):
                assert (
                    len(z) == 308
                    and z.index.is_unique
                    and set(z.index) == set(panel)
                    and z.checkpoint.nunique() == 1
                )
                assert all(z.paper[q] == panel[q] for q in panel)
            for col in (
                "hit_D",
                "hit_E",
                "hit_P",
                "novel_scaffold",
                "alternative_scaffold_recall",
                "valid",
                "diversity",
                "verified_local",
                "contradictions",
                "undecidable",
            ):
                if col not in frame:
                    continue
                d = (x[col].astype(float) - y[col].astype(float)).dropna()
                if d.empty:
                    continue
                mean, lo, hi = clustered_ci_columns(
                    x.loc[d.index, "paper"].tolist(),
                    d.to_numpy()[:, None],
                    n_boot=10000,
                )[0]
                out.append(
                    dict(
                        K=k,
                        left=a,
                        right=b,
                        metric=col,
                        n=len(d),
                        papers=x.loc[d.index, "paper"].nunique(),
                        difference=mean,
                        low=lo,
                        high=hi,
                    )
                )
    return pd.DataFrame(out)


def evaluate(w, folder, tokenizer_path):
    from transformers import AutoTokenizer
    from experiments.sarsmith_round2.infer import queries
    from sarsmith_model.round2 import Arm

    expected = queries(w.parent, "qualification")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    for a in arms:
        d = folder / a
        if not (d / "complete.json").exists():
            continue
        meta = json.loads((d / "complete.json").read_text())
        identity = meta["identity"]
        if identity["mode"] != "production" or identity["arm"]["name"] != a:
            raise ValueError("arm mismatch")
        observed = json.loads(
            next(
                l
                for l in (w / (a + ".metrics.jsonl")).read_text().splitlines()
                if '"event": "startup"' in l
            )
        )["identity"]
        if observed != identity:
            raise ValueError("production release mismatch")
        paths = sorted((d / "qualification").glob("*.json"))
        if len(paths) < 308:
            continue
        df = score_qualified(paths, expected, Arm(a), meta["checkpoint"], tokenizer)
        dst = w / (a + ".qualified.parquet")
        df.drop(columns=["status_counts", "direct_strata"], errors="ignore").to_parquet(
            dst.with_suffix(".tmp")
        )
        dst.with_suffix(".tmp").replace(dst)


def report(w):
    refs = pd.read_csv(w.parent / "dataset/validation_core_refs.csv")
    assert (
        len(refs) == 1124
        and refs.paper_id.nunique() == 112
        and refs.prompt_group_M2.nunique() == 308
    )
    assert refs.groupby("prompt_group_M2").paper_id.nunique().max() == 1
    panel = (
        refs.groupby(["prompt_group_M2", "paper_id"]).size().reset_index(name="records")
    )
    curve = pd.DataFrame([r for a in arms for r in curves(w, a)])
    best = curve.loc[curve.groupby("arm").query_y.idxmin()]
    live = pd.read_csv(w / "status.csv")
    speed = []
    for a in live.itertuples():
        if pd.isna(a.step):
            continue
        u = [
            json.loads(l)
            for l in (w / (a.arm + ".metrics.jsonl")).read_text().splitlines()
            if '"event": "train"' in l
        ][-50:]
        sec = sum(e["seconds"] for e in u)
        speed.append(
            dict(
                arm=a.arm,
                n=len(u),
                updates_h=len(u) * 3600 / sec,
                supervised_s=sum(
                    sum(v for k, v in e["counts"].items() if k != "-") for e in u
                )
                / sec,
                all_tokens_s=sum(e["tokens"] for e in u) / sec,
            )
        )
    sheets = {
        "Live": live,
        "Held jobs": held(w),
        "Throughput": pd.DataFrame(speed),
        "Provisional minima": best,
        "Curves": curve,
        "Matched": matches(curve),
        "Validation": panel,
        "Design": pd.DataFrame(
            {
                "arm": arms,
                "dataset": ["12K"] * 2 + ["Extended"] * 2,
                "generation": ["continuous", "hierarchical"] * 2,
                "validation": ["Pending best checkpoint qualification"] * 4,
            }
        ),
    }
    sheets["Notes"] = pd.DataFrame(
        {
            "Interpretation": [
                "Validation only. K=1,2,5,10,20 from twenty ordered slots. Invalid and duplicate products consume slots.",
                "A4 minus A2 and A5 minus A3 estimate the dataset effect within architecture. A3 minus A2 and A5 minus A4 estimate architecture effects.",
                "Best weights per arm use minimum full validation product query NLL. Running minima are provisional.",
                "Token comparisons linearly interpolate between observed validations inside common support only. Never used to select weights.",
                "Supervised includes H S Y formatting and end tokens. Content excludes formatting and end. Masked inputs excluded.",
                "Fixed training diagnostics use different 64-record subsets across populations. Interpret gaps within arm only.",
                "Time includes logged training and evaluation. Excludes queue, checkpoint writes and startup. Throughput uses up to 50 recent updates.",
                "Primary generation endpoint is alternative scaffold Hit@20 on eligible queries. Check Exact Hit@20, product NLL and reasoning quality alongside cost.",
                "Individual confidence intervals use 10000 publication draws. Secondary endpoints are descriptive. No inference about between-seed variance.",
                "Validation relative to 12K. Same number of steps does not imply equal LR, warmup or exposure. No test access.",
                "Last generated " + datetime.now().isoformat(timespec="seconds"),
            ]
        }
    )
    frames = [
        pd.read_parquet(w / (a + ".qualified.parquet"))
        for a in arms
        if (w / (a + ".qualified.parquet")).exists()
    ]
    if frames:
        scored = pd.concat(frames, ignore_index=True)
        sheets["Generation"] = (
            scored.groupby(["model", "K"]).mean(numeric_only=True).reset_index()
        )
        sheets["Denominators"] = scored.groupby(["model", "K"]).count().reset_index()
        sheets["Paired"] = paired(
            scored, dict(zip(panel.prompt_group_M2, panel.paper_id))
        )
        sheets["Design"].loc[sheets["Design"].arm.isin(scored.model), "validation"] = (
            "Qualified, scored"
        )
    tmp = w / "Dataset-decision.tmp.xlsx"
    with pd.ExcelWriter(tmp, engine="xlsxwriter") as writer:
        for name, data in sheets.items():
            if data.empty:
                continue
            data.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
            ws = writer.sheets[name]
            ws.set_column(0, len(data.columns) - 1, 18)
            ws.autofilter(0, 0, len(data), len(data.columns) - 1)
            if name == "Held jobs":
                ws.set_column(1, 3, 36)
            if name == "Notes":
                ws.set_column(0, 0, 160)
            if name == "Validation":
                ws.set_column(0, 0, 40)
            if name == "Design":
                ws.set_column(3, 3, 48)
        for j, axis in enumerate(["step", "supervised"]):
            chart = writer.book.add_chart(
                {"type": "scatter", "subtype": "straight_with_markers"}
            )
            for a, idx in curve.groupby("arm").groups.items():
                lo = min(idx) + 1
                hi = max(idx) + 1
                chart.add_series(
                    dict(
                        name=a,
                        categories=[
                            "Curves",
                            lo,
                            curve.columns.get_loc(axis),
                            hi,
                            curve.columns.get_loc(axis),
                        ],
                        values=[
                            "Curves",
                            lo,
                            curve.columns.get_loc("query_y"),
                            hi,
                            curve.columns.get_loc("query_y"),
                        ],
                    )
                )
            chart.set_x_axis({"name": axis})
            chart.set_y_axis({"name": "Validation query product NLL"})
            writer.sheets["Design"].insert_chart(7 + j * 17, 0, chart)
    os.replace(tmp, w / "Dataset-decision.xlsx")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--qualified", type=Path)
    parser.add_argument("--tokenizer")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    w = Path.home() / "Documents/SARsmith/round2/wave1"
    if args.qualified:
        if not args.tokenizer:
            parser.error("supply local pinned tokenizer")
        evaluate(w, args.qualified, args.tokenizer)
    if args.follow:
        import time, traceback, fcntl

        lock = (w / "factorial.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = None
        while True:
            try:
                current = (w / "status.csv").stat().st_mtime_ns
                if current != stamp:
                    report(w)
                    print(datetime.now(), "Updated read-only comparison", flush=True)
                    stamp = current
            except Exception:
                traceback.print_exc()
            time.sleep(30)
    else:
        report(w)
