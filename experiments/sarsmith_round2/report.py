"""Local review curves and registry. Only bounded development traces."""

import json, statistics, os, sys
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
from sarsmith_model.round2 import IDS
from sarsmith_model.round2_decode import extract
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product

RDLogger.DisableLog("rdApp.*")


def report(root):
    curves = []
    picks = []
    traces = []
    checks = []
    history = []
    for f in sorted((root / "evidence").glob("*/*/*/run.jsonl")):
        m = f.parent.name
        rev = f.parent.parent.name
        host = f.parents[2].name
        if m not in IDS:
            continue
        records = [json.loads(x) for x in f.read_text().splitlines() if x.endswith("}")]
        ex = f.parent / "exit"
        kind = f.parent.parent / "mode"
        key = dict(
            arm=m,
            host=host,
            revision=rev,
            stage=kind.read_text().strip() if kind.exists() else "overfit",
        )
        status = (
            (
                "failed"
                if ex.read_text().strip() != "0"
                else "completed"
                if records and records[-1].get("done")
                else "incomplete"
            )
            if ex.exists()
            else "started"
        )
        if (f.parent / "interruption.txt").exists() and not ex.exists():
            status = "interrupted"
        history.append(dict(**key, status=status, path=str(f)))
        for r in records:
            if "phase" in r:
                curves.append(
                    dict(
                        **key,
                        **{k: v for k, v in r.items() if k != "loss"},
                        **r["loss"],
                    )
                )
            elif "raw" in r:
                fields = extract(r["raw"], r["task"])
                y = (
                    parse_benchmark_product(r["raw"], allow_tier3=True).smiles
                    if "Y" in r["task"]
                    else None
                )
                mol = Chem.MolFromSmiles(y) if y else None
                traces.append(
                    dict(
                        **key,
                        **r,
                        strict=bool(fields),
                        parsed=y,
                        canonical=Chem.MolToSmiles(mol) if mol else None,
                    )
                )
            else:
                checks.append(dict(**key, evidence=json.dumps(r)))
        if rev in ("59e9080", "7ff914d"):
            continue

        def series(phase):
            return [r for r in records if r.get("phase") == phase]

        updates = series("update")
        v = series("validation")
        tr = series("fixed")
        pick = dict(**key, status=status, step=max([r["step"] for r in updates] + [0]))
        if updates:
            steady = updates[1:] or updates
            pick.update(
                seconds_per_update=statistics.median(r["seconds"] for r in steady),
                tokens_s=sum(r["tokens"] for r in steady)
                / sum(r["seconds"] for r in steady),
                peak_GiB=max(r["peak"] for r in updates) / 2**30,
            )
        if v and tr:
            pick.update(
                frozen_Y=tr[0]["loss"]["Y"],
                fixed_Y=tr[-1]["loss"]["Y"],
                initial_val_Y=v[0]["loss"]["Y"],
                last_val_Y=v[-1]["loss"]["Y"],
                gap=v[-1]["loss"]["Y"] - tr[-1]["loss"]["Y"],
                validation_s=v[-1]["seconds"],
            )
        for r in records:
            for k in (
                "size",
                "resume_loss_max_delta",
                "lr_equal",
                "isolated",
                "prediction_error",
                "critic_lora_gradient",
            ):
                if k in r:
                    pick[k] = r[k]
        picks.append(pick)
    for m in IDS:
        if not any(x["arm"] == m for x in picks):
            picks.append(dict(arm=m, status="pending"))
    from acceptance import inspect

    tables = {
        "Evidence gates": inspect(root),
        "Coverage": pd.read_csv(root / "coverage.csv"),
        "Development": pd.DataFrame(picks).sort_values("arm"),
        "All attempts": pd.DataFrame(history),
        "Gradients and checks": pd.DataFrame(checks),
        "Traces": pd.DataFrame(traces),
        "Data": pd.read_csv(root / "dataset/waterfall.csv"),
        "Sampler": pd.read_csv(root / "review/sampling.csv"),
    }
    for label in ("Core validation", "Generation calls", "Absent objectives"):
        path = root / (label + ".jsonl")
        if path.exists() and path.stat().st_size > 2:
            tables[label] = pd.read_json(path, lines=True)
    diagnostics = []
    for f in sorted((root / "evidence").glob("*/*/*/diagnostic.jsonl")):
        for line in f.read_text().splitlines():
            if line.endswith("}"):
                diagnostics.append(
                    dict(
                        arm=f.parent.name,
                        revision=f.parent.parent.name,
                        **json.loads(line),
                    )
                )
    if diagnostics:
        d = pd.DataFrame(diagnostics)
        tables["Reload diagnostics"] = d
        if "condition" in d:
            pairs = d.dropna(subset=["condition"]).pivot(
                index=["arm", "revision", "pair"], columns="condition", values="nll"
            )
            tables["Paired product NLL"] = pairs.reset_index()
    from cycle_audit import audit

    cycles, outcomes = audit(root)
    if not cycles.empty:
        tables["Cycles and cost"] = cycles
        tables["Schema and chemistry"] = outcomes
        cycles.to_csv(root / "cycle_cost.csv", index=False)
        outcomes.to_csv(root / "cycle_outcomes.csv", index=False)
    from review_gates import build

    tables = {**build(root, tables["Evidence gates"], cycles), **tables}
    if "Generation calls" in tables:
        from call_audit import summarize

        tables["Decoding QA"], tables["Limits and placeholders"] = summarize(root)
    if (root / "fixture_scoring.csv").exists():
        tables["Fixed fixture scoring"] = pd.read_csv(root / "fixture_scoring.csv")
    for csv, title in [
        ("matched_prompts", "Paired prompt draws"),
        ("matched_summary", "Prompt comparison"),
    ]:
        if (root / (csv + ".csv")).is_file():
            tables[title] = pd.read_csv(root / (csv + ".csv"), dtype={"seed": str})
    tables["Encoder coverage"] = pd.read_json(root / "alignment.json")
    df = pd.DataFrame(curves)
    if not df.empty:
        tables["Dynamics"] = df
        tables["Dynamics"]["exploratory"] = df.revision.isin(["59e9080", "7ff914d"])
    path = root / "Development.tmp.xlsx"
    with pd.ExcelWriter(
        path,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_urls": False, "strings_to_formulas": False}
        },
    ) as w:
        book = w.book
        fmt = book.add_format(dict(bg_color="#154457", bold=True, font_color="white"))
        for title, table in tables.items():
            table.to_excel(w, sheet_name=title, index=False)
            ws = w.sheets[title]
            ws.freeze_panes(1, 1)
            if len(table.columns):
                ws.autofilter(0, 0, len(table), len(table.columns) - 1)
            for j, c in enumerate(table.columns):
                ws.write(0, j, c, fmt)
                ws.set_column(
                    j,
                    j,
                    max(
                        15,
                        min(
                            72,
                            len(c) + 5
                            if c not in ("raw", "prompt", "evidence", "path")
                            else 72,
                        ),
                    ),
                )
        if not df.empty:
            sheet = book.add_worksheet("Product curves")
            i = 0
            for (m, rev), g in df.groupby(["arm", "revision"]):
                v = g[g.phase == "validation"]
                t = g[g.phase == "fixed"]
                if len(v) < 2 or len(t) < 2:
                    continue
                ch = book.add_chart({"type": "line"})
                for rows, name in [(t, "Fixed training"), (v, "Validation")]:
                    ch.add_series(
                        dict(
                            name=name,
                            values=list_values(sheet, rows.Y, i, name),
                            categories=list_values(sheet, rows.step, i, name + " step"),
                        )
                    )
                ch.set_title(
                    {
                        "name": m
                        + " "
                        + rev
                        + (" exploratory" if rev == "59e9080" else "")
                    }
                )
                ch.set_x_axis({"name": "Optimizer step"})
                ch.set_y_axis({"name": "Product NLL"})
                sheet.insert_chart(16 * (i // 2), 8 * (i % 2), ch)
                i += 1
    os.replace(path, root / "Development.xlsx")
    (root / "qa.json").write_text(json.dumps(picks, indent=2))


def list_values(sheet, series, i, name):
    col = (
        20
        + i * 4
        + {
            "Fixed training": 0,
            "Validation": 1,
            "Fixed training step": 2,
            "Validation step": 3,
        }[name]
    )
    sheet.write_column(0, col, series.tolist())
    return ["Product curves", 0, col, len(series) - 1, col]


if __name__ == "__main__":
    report(Path(sys.argv[1]))
