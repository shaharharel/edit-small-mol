"""Live common validation, exposure reconstruction and JEPA diagnostics."""

import pandas as pd, json, os, time, traceback
from pathlib import Path
from wave_factorial import curves
from wave_watch import BASE as W
from sarsmith_model.round2 import epoch, norm, Arm
from v20_dispatch import ARMS


def cache_orders():
    f = W / "sampler_replay.parquet"
    if not f.exists():
        d = pd.read_parquet(W.parent / "dataset/train.parquet")
        data = d[d.eligible].to_dict("records")
        out = []
        for a in ["A1", "A2", "A4"]:
            for e in range(5):
                seq = epoch(data, Arm(a), e)
                for j, (r, m) in enumerate(seq):
                    out.append(
                        (
                            a,
                            e,
                            j // 16,
                            r["pair_uid"],
                            norm(r["H"]) if "H" in m else "",
                            norm(r["S"]) if "S" in m else "",
                            r["canonY"] if "Y" in m else "",
                            (r["canonX"] + ">>" + r["canonY"]) if "Y" in m else "",
                        )
                    )
        df = pd.DataFrame(out, columns="family e batch uid H S Y XY".split())
        df["step"] = (
            df.groupby("family", sort=False)
            .apply(
                lambda x: x.groupby(["e", "batch"], sort=False).ngroup() + 1,
                include_groups=False,
            )
            .reset_index(level=0, drop=True)
        )
        df.to_parquet(f, index=False)
    return pd.read_parquet(f)


def export(orders):
    evolution = []
    checkpoints = []
    manifest = []
    recovery = []
    jepa = []
    status = pd.read_csv(W / "status.csv").set_index("arm")
    for a in ARMS:
        events = [
            json.loads(l) for l in (W / (a + ".metrics.jsonl")).read_text().splitlines()
        ]
        startup = next(e for e in events if e["event"] == "startup")
        updates = {}
        vals = {}
        best = {}
        for event_idx, e in enumerate(events):
            if e["event"] == "resume":
                for store in (updates, vals, best):
                    for k in list(store):
                        if k > e["step"]:
                            store.pop(k)
                first = next(
                    (i for i in events[event_idx + 1 :] if i["event"] == "train"), None
                )
                ck = next(
                    (
                        i
                        for i in reversed(events[:event_idx])
                        if i["event"] == "checkpoint" and i["step"] == e["step"]
                    ),
                    {},
                )
                recovery.append(
                    dict(
                        arm=a,
                        step=e["step"],
                        lr=str(e["lr"]),
                        wall=e["wall"],
                        checkpoint_hash=ck.get("sha256"),
                        next_step=first and first["step"],
                        continuous=first and first["step"] == e["step"] + 1,
                        lr_restored=first and first["lr"] in e["lr"],
                        finite_gradient=first and 0 < first["grad_norm"] < float("inf"),
                        evidence="Optimizer and RNG restoration tested in rehearsal. Production events expose LR, gradient and steps only.",
                    )
                )
            if e["event"] in ("train", "evaluation", "best"):
                {"train": updates, "evaluation": vals, "best": best}[e["event"]][
                    e["step"]
                ] = e
        family = "A1" if a == "A1" else "A2" if a in ("A2", "A3") else "A4"
        subset = orders[orders.family == family]
        if not best:
            continue
        bstep = min(best, key=lambda k: best[k]["score"])
        for r in curves(W, a):
            step = r["step"]
            e = vals[step]
            v = e["common"]
            f = e["diagnostic"]
            r.update(
                fixed_queries=f["queries"],
                **{"fixed_" + k: z for k, z in f["loss"].items()},
                **{"validation_tokens_" + k: z for k, z in v["tokens"].items()},
            )
            evolution.append(r)
            if a.startswith("B"):
                recent = [
                    updates[i]
                    for i in range(max(1, step - 49), step + 1)
                    if i in updates
                ]
                denom = sum(u["aligned"] for u in recent)
                jepa.append(
                    dict(
                        arm=a,
                        step=step,
                        aligned=v["aligned"],
                        train_last50=sum(u["alignment_sum"] for u in recent) / denom
                        if denom
                        else None,
                        prediction_variance_ratio=v["variance"]
                        / (1.4366361 if a in ("B1", "B3") else 1.295168),
                        common=v["alignment"],
                        constant=v["constant"],
                        difference=v["alignment"] - v["constant"],
                        variance=v["variance"],
                        fixed_train=f["alignment"],
                        fixed_constant=f["constant"],
                        train_var=f["variance"],
                    )
                )
            if step == bstep:
                seen = subset[subset.step <= step]
                current = seen[seen.e == seen.e.max()]
                for k in "HSY":
                    assert (
                        current[k].replace("", None).nunique()
                        == updates[step]["exposure"][k]
                    ), (a, k, step)
                checkpoints.append(
                    dict(
                        arm=a,
                        final=status.at[a, "state"] == "complete",
                        step=step,
                        epoch=r["epoch"],
                        query_y=r["query_y"],
                        token_y=r["loss_Y"],
                        H=r.get("loss_H"),
                        S=r.get("loss_S"),
                        F=r["loss_F"],
                        fixed_query_y=r["fixed_y"],
                        gap=r["gap"],
                        supervised=r["supervised"],
                        **{
                            "unique_" + k: seen[k].replace("", None).nunique()
                            for k in ["H", "S", "Y", "XY"]
                        },
                        trainable=startup["params"],
                        active_per_task=startup["params"] // 2
                        if a == "A6"
                        else startup["params"],
                        compute_h=r["compute_h"],
                        sha256=best[step]["sha256"],
                    )
                )
        manifest.append(
            dict(
                arm=a,
                device=startup["device"],
                training_data=family,
                observed=len(updates),
                missing=max(updates) - len(updates),
                train_hours=sum(e["seconds"] for e in events if e["event"] == "train")
                / 3600,
                checkpoint=status.at[a, "latest"],
                validation_records=1124,
                queries=308,
                publications=112,
            )
        )
    curves_df = pd.DataFrame(evolution)
    controls = []
    for a, b in [
        ("A6", "A5"),
        ("A4", "A2"),
        ("A5", "A3"),
        ("B1", "A4"),
        ("B2", "A4"),
        ("B3", "A5"),
        ("B4", "A5"),
    ]:
        x, y = [curves_df[curves_df.arm == m].set_index("step") for m in [a, b]]
        dif = (
            x[["loss_H", "loss_S", "loss_Y", "loss_F", "query_y"]]
            - y[["loss_H", "loss_S", "loss_Y", "loss_F", "query_y"]]
        )
        controls.append(dif.dropna().reset_index().assign(arm=a, control=b))
    sheets = {
        "Best": pd.DataFrame(checkpoints),
        "Matched differences": pd.concat(controls),
        "Registry": pd.DataFrame(manifest),
        "Curves": curves_df,
        "JEPA": pd.DataFrame(jepa),
        "Restarts": pd.DataFrame(recovery),
    }
    for key, fn in [
        ("Predictability", "jepa_predictability"),
        ("Descriptors", "descriptor_R2"),
        ("Multiplicity", "ambiguity"),
        ("Dispatch", "validation20v2/dispatch"),
    ]:
        sheets[key] = pd.read_csv(W / (fn + ".csv"))
    sheets["Tiny gradient probe"] = pd.read_csv(W / "fixture_gradients.csv")
    sheets["Within variance"] = pd.read_csv(W / "conditional_variance.csv")
    sheets["Definitions"] = pd.DataFrame(
        {
            "Notes": [
                "Only A1 receives no reference reasoning. A2/A4/B1/B2 see it in the causal prefix. A3/A5/A6/B3/B4 receive it as separate prompt context.",
                "query_y averages per-record mean product NLL inside query, then across 308 queries. H S Y F E are token averages. E is the end token.",
                "Fixed train uses 64 sampled records per population in eval mode. Gap = common query_y minus fixed query_y. Compare trajectories within population.",
                "Unique counts are deterministic sampler replay through best step, cross-checked against epoch exposure. XY counts directed molecular pairs, not edit templates.",
                "A6 has four rank-16 adapters, shared plus one active per task. Other generators use shared rank 32. B totals include the training-only projection.",
                "JEPA covers 938 cached pairs. Descriptor Smooth L1 and graph MSE have different scales. Negative difference favors the learned head.",
                "CPU baselines fit eligible training data only. Graph uses fixed 96-dimensional random projection of parent. Text uses 128 hashed unigram/bigram features.",
                "Compute hours sum instrumented train and evaluation calls through best step. They exclude staging, serialization and queue delays.",
                "Matched differences are arm minus control. Best checkpoint is provisional while training continues. No test data used.",
            ]
        }
    )
    with pd.ExcelWriter(W / "Dynamics.tmp.xlsx", engine="xlsxwriter") as writer:
        for name, df in sheets.items():
            if df.empty:
                continue
            df.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
            ws = writer.sheets[name]
            ws.set_column(0, len(df.columns) - 1, 19 if name != "Definitions" else 165)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
        for a, idx in curves_df.groupby("arm").groups.items():
            ws = writer.book.add_worksheet(a)
            for j, key in enumerate(["query_y", "H", "S", "Y", "F", "E"]):
                chart = writer.book.add_chart(
                    {"type": "scatter", "subtype": "straight_with_markers"}
                )
                for col in (
                    ["query_y", "fixed_y"] if not j else ["loss_" + key, "fixed_" + key]
                ):
                    if curves_df.loc[idx, col].notna().any():
                        chart.add_series(
                            dict(
                                name=col,
                                categories=["Curves", min(idx) + 1, 1, max(idx) + 1, 1],
                                values=[
                                    "Curves",
                                    min(idx) + 1,
                                    curves_df.columns.get_loc(col),
                                    max(idx) + 1,
                                    curves_df.columns.get_loc(col),
                                ],
                            )
                        )
                if chart.series:
                    chart.set_title({"name": a + " " + key + " NLL by update"})
                    ws.insert_chart(j // 2 * 17, j % 2 * 9, chart)
    os.replace(W / "Dynamics.tmp.xlsx", W / "Dynamics.xlsx")


if __name__ == "__main__":
    orders = cache_orders()
    while True:
        try:
            export(orders)
            print("refreshed", time.ctime(), flush=True)
        except Exception:
            traceback.print_exc()
        time.sleep(300)
