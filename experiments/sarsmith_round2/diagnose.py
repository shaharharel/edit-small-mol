"""Post-update QA only. Load a completed development save in a fresh process."""

import json, torch, random, sys, hashlib, time, os
from pathlib import Path
from sarsmith_model.backbone import build_arm
from sarsmith_model.compatibility import Critic, text_features
from sarsmith_model.round2 import Arm, SEED, MODULES, forward, encode, heads, alignment
from sarsmith_model.round2_training import digest
from sarsmith_model.plan_intervention import _derangement
from sarsmith_model.round2_decode import own, hf_call


def emit(**x):
    print(json.dumps(x, allow_nan=False), flush=True)


@torch.no_grad()
def check(root, name, model_path):
    src = root / name
    assert (src / "exit").read_text().strip() == "0"
    logs = [json.loads(l) for l in (src / "run.jsonl").read_text().splitlines()]
    assert logs[-1].get("done")
    artifact = next(z for z in logs if "checkpoint" in z)
    path = Path(artifact["checkpoint"])
    assert (
        path.name == "latest.pt"
        and path.parent.name.startswith("sar2." + name + ".")
        and path.parent.parent == Path("/dev/shm")
    )
    assert path.stat().st_size == artifact["size"]
    fingerprint = digest(path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["step"] == 10
    arm = Arm(name, {"C1": "A4", "C2": "A4", "D1": "B1"}.get(name, ""))
    torch.manual_seed(SEED)
    model, tok, ev = build_arm(
        model_path,
        ["shared"] + (["taskH", "taskS", "taskY"] if arm.specialized else []),
        arm.rank,
        2 * arm.rank,
        0.05,
        MODULES,
        verbose=False,
    )
    model.eval()
    params = {k: w for k, w in model.named_parameters() if "lora_" in k}
    if arm.encoder:
        head = (
            heads(model.config.hidden_size, 38 if arm.encoder == "descriptor" else 2048)
            .cuda()
            .eval()
        )
        params.update({"head." + k: v for k, v in head.named_parameters()})
    if name == "D1":
        c = Critic(38)
        c.load_state_dict(
            torch.load(root / "critic.pt", weights_only=True, map_location="cpu")
        )
        c.cuda().eval().requires_grad_(False)
    assert set(state["params"]) == set(params)
    for k, w in params.items():
        w.copy_(state["params"][k])
    del state
    fixture = json.loads((root / "fixture.json").read_text())
    val = [r for r in fixture[16:32] if not arm.core or r["core"]]
    assert all(z["partition"] == "validation" for z in val)
    y = 0.0
    tokens = 0
    for r in val:
        x = next(encode(tok, r, arm, "Y"))
        l, h = forward(model, arm, x)
        y += float(l["Y"].sum())
        tokens += len(l["Y"])
    expected = [z["loss"]["Y"] for z in logs if z.get("phase") == "validation"][-1]
    emit(
        name=name,
        checkpoint=fingerprint,
        records=len(val),
        Y=y / tokens,
        expected=expected,
        abs_error=abs(y / tokens - expected),
    )
    assert abs(y / tokens - expected) < 1e-5
    data = torch.load("../panel.pt", map_location="cpu", weights_only=True)
    held = [data["rows"][k] for k in data["validation"][:4]]
    assert all(r["partition"] == "validation" and r["core"] for r in held)
    donors = _derangement(
        len(held), random.Random(SEED), lambda i, j: held[i]["X"] == held[j]["X"]
    )
    preds = []
    targets = []
    contexts = []
    for i, r in enumerate(held):
        for cond in ["correct", "shuffled", "absent"] if name != "A1" else ["absent"]:
            other = held[donors[i]]
            rec = (
                r
                if cond == "correct"
                else dict(r, H=other["H"], S=other["S"])
                if cond == "shuffled"
                else dict(r, H="", S="")
            )
            x = next(encode(tok, rec, arm, "Y"))
            l, h = forward(model, arm, x)
            result = dict(
                pair=r["pair_uid"],
                condition=cond,
                nll=float(l["Y"].mean()),
                tokens=len(l["Y"]),
                prompt=x["prompt"],
            )
            if arm.encoder and cond == "correct":
                d = torch.tensor(r[arm.encoder], device="cuda")
                pred = head(h)
                preds.append(pred)
                targets.append(d)
                contexts.append(text_features(r).cuda())
                result.update(
                    alignment=float(alignment(pred, d, arm.encoder)),
                    zero=float(alignment(torch.zeros_like(d), d, arm.encoder)),
                    pred_norm=float(pred.norm()),
                    target_norm=float(d.norm()),
                    pred_first=pred[:8].tolist(),
                    target_first=d[:8].tolist(),
                )
            emit(**result)
    if preds:
        a = torch.stack(preds)
        b = torch.stack(targets)
        emit(
            pred_var=float(a.var(0).mean()),
            target_var=float(b.var(0).mean()),
            mean_pred_norm=float(a.norm(dim=1).mean()),
            mean_target_norm=float(b.norm(dim=1).mean()),
        )
        if name == "D1":
            ctx = torch.stack(contexts)
            for label, d in [
                ("observed", b),
                ("predicted", a),
                ("shuffled", b[donors]),
                ("zero", b * 0),
            ]:
                emit(delta=label, probabilities=c(ctx, d).sigmoid().tolist())
    # Novel draws from seen objective-bearing fitting contexts diagnose schema learning.
    # Never use the generated candidates for model selection.
    examples = fixture[32:48] if arm.core else fixture[:16]
    if name.startswith("C"):
        negative = json.loads((root / "negative.json").read_text())[name]
        examples = negative + examples[len(negative) :]
    complete = next(
        z
        for pattern in ("GHS", "G-S", "GH-", "G--")
        for z in reversed(examples)
        if z["pattern"] == pattern and z["G"]
    )
    emit(seen_pattern=complete["pattern"], seen_pair=complete["pair_uid"])
    assert complete["partition"] == "train"
    row = dict(
        X=complete["X"], G=complete["G"], query_id="train_" + complete["pair_uid"]
    )
    generated = own("seen", arm, row, fingerprint, hf_call(model, tok, arm), 2)
    emit(
        training_example=complete["pair_uid"],
        slots=len(generated["attempts"]),
        ok=sum(a["status"] == "ok" for a in generated["attempts"]),
        done=True,
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
