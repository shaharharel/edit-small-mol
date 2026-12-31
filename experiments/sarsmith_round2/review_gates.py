"""Development evidence across fixed panels. Never combine budgets or select checkpoints."""

import pandas as pd
import json


def build(root, qa, cycles):
    rows = []
    margins = []
    for path in sorted((root / "evidence").glob("*/*/*/run.jsonl")):
        mode = path.parents[1] / "mode"
        if not mode.exists():
            continue
        stage = mode.read_text().strip()
        if stage not in ("heldout", "margin_check", "concise", "tags"):
            continue
        data = [json.loads(s) for s in path.read_text().splitlines() if s.endswith("}")]
        for record in data:
            if "pairs" in record:
                margins.extend(
                    dict(arm=path.parent.name, step=record["step"], **r)
                    for r in record["pairs"]
                )
            if "token_budget" in record:
                rows.append(
                    dict(
                        arm=path.parent.name,
                        stage=stage,
                        revision=path.parents[1].name,
                        **record,
                    )
                )
    tables = {}
    if rows:
        batch = pd.DataFrame(rows)
        batch["alignment_minus_train_mean"] = batch.alignment - batch.constant
        tables["Independent reload"] = batch
    if margins:
        tables["Counterfactual pairs"] = pd.DataFrame(margins)
    if not cycles.empty:
        out = qa[
            [
                "arm",
                "overfit_fixed_Y_change",
                "replay_val_Y_change",
                "resume",
                "reload",
                "isolation",
                "prefix",
                "alignment_change",
                "hinge_change",
                "critic_gradient",
            ]
        ].copy()
        for stage in ["replay", "reciprocal", "cycle30", "heldout", "concise", "tags"]:
            c = cycles[cycles.stage == stage]
            if c.empty:
                continue
            v = (
                c[
                    [
                        "arm",
                        "slots",
                        "strict",
                        "valid",
                        "changed",
                        "calls",
                        "truncated_calls",
                    ]
                ]
                .copy()
                .set_index("arm")
            )
            v["limit_rate"] = v.truncated_calls / v.calls
            out = out.join(v.add_prefix(stage + "_"), on="arm", validate="one_to_one")
        out.insert(1, "production", "Blocked pending approval and full validation")
        out.insert(
            2,
            "reason",
            out.arm.map(
                lambda n: (
                    "Critic calibration and B selection pending"
                    if n == "D1"
                    else "Sparse negatives and parent selection pending"
                    if n.startswith("C")
                    else "No validation advantage established"
                )
            ),
        )
        out.to_csv(root / "review_matrix.csv", index=False)
        tables["QA matrix"] = out
    return tables
