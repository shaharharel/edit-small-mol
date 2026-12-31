"""Rebuild the training dashboard strictly from the local wave-one probes."""

import json
import pandas as pd


def report(base, rows, now):
    tmp = base / "current.tmp.xlsx"
    curves = []
    overview = []
    for r in rows:
        arm = r["arm"]
        exp = r.get("exposure") or {}
        overview.append(
            dict(
                Arm=arm,
                Host=r["host"],
                Job=r.get("job"),
                State=r["state"],
                Update=r.get("step"),
                Epoch=r.get("epoch"),
                Validation=r.get("val_step"),
                QueryNLL=r.get("val_Y"),
                Best=r.get("best_query_y"),
                Gradient=r.get("grad"),
                LR=r.get("lr"),
                Products=exp.get("Y"),
                Queries=exp.get("query"),
                Checkpoint=r.get("latest"),
                Latest=r.get("latest_present"),
                BestFile=r.get("best_present"),
                GPU=r.get("gpu"),
                Free=r.get("disk"),
                Hours=r.get("remaining_compute_hours"),
            )
        )
        path = base / (arm + ".metrics.jsonl")
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            e = json.loads(line)
            if e["event"] != "evaluation":
                continue
            v = e["common"]
            gap = (
                v["alignment"] - v["constant"]
                if v.get("alignment") is not None and v.get("constant") is not None
                else None
            )
            curves.append(
                dict(
                    Arm=arm,
                    Step=e["step"],
                    Epoch=e["epoch"],
                    QueryNLL=v["query_y"],
                    Records=v["records"],
                    Queries=v["queries"],
                    Seconds=v["seconds"],
                    Alignment=v.get("alignment"),
                    Constant=v.get("constant"),
                    Delta=gap,
                    Variance=v.get("variance"),
                    **{"Val_" + k: value for k, value in v["loss"].items()},
                    **{
                        "Fixed_" + k: value
                        for k, value in e["diagnostic"]["loss"].items()
                    },
                )
            )
    with pd.ExcelWriter(tmp, engine="xlsxwriter") as writer:
        book = writer.book
        title = book.add_format(
            dict(
                bg_color="#143452",
                font_color="white",
                bold=True,
                font_size=14,
                valign="vcenter",
            )
        )
        for name, items, note in [
            (
                "Production",
                overview,
                "Hours estimate remaining five-epoch compute only. Queue waits, saves, restarts and early stopping are excluded. Exposure counts reset each epoch.",
            ),
            (
                "Common",
                curves,
                "QueryNLL selects checkpoints. Val and Fixed are field losses. Delta is alignment minus the constant predictor. Blanks indicate unavailable measurements.",
            ),
        ]:
            if not items:
                continue
            df = pd.DataFrame(items)
            df.to_excel(writer, sheet_name=name, index=False, header=False, startrow=4)
            ws = writer.sheets[name]
            ws.merge_range(
                "A1:J1",
                f"SARsmith   /   {name}    ·    {now:%Y-%m-%d %H:%M} Israel",
                title,
            )
            ws.set_row(0, 30)
            ws.write(1, 0, note)
            ws.freeze_panes(4, 1)
            ws.add_table(
                3,
                0,
                len(df) + 3,
                len(df.columns) - 1,
                {
                    "columns": [{"header": c} for c in df.columns],
                    "style": "Table Style Medium 2",
                },
            )
            ws.set_column(0, len(df.columns) - 1, 16)
            if name == "Production":
                ws.set_column(3, 3, 50)
                ws.set_column(16, 16, 25)
            else:
                chart = book.add_chart(
                    {"type": "scatter", "subtype": "straight_with_markers"}
                )
                for arm, indices in df.groupby("Arm").groups.items():
                    lo, hi = min(indices) + 4, max(indices) + 4
                    chart.add_series(
                        dict(
                            name=arm,
                            categories=[name, lo, 1, hi, 1],
                            values=[name, lo, 3, hi, 3],
                        )
                    )
                chart.set_x_axis({"name": "Optimizer update"})
                chart.set_y_axis({"name": "Common query product NLL"})
                writer.sheets["Production"].insert_chart(
                    "B17", chart, {"x_scale": 1.6, "y_scale": 1.2}
                )
    tmp.replace(base / "Production.xlsx")
