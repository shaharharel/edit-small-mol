"""Ten real rotating batches, validation generation, no production or test mode."""

from pathlib import Path
import time, sys, json, random, torch
from sarsmith_model.backbone import build_arm
from sarsmith_model.round2 import Arm, SEED, MODULES
from sarsmith_model.round2_training import Engine, batches, digest, Critic
from sarsmith_model.round2_decode import own, hf_call


def log(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)


def main(name, path, scratch):
    arm = Arm(name, {"C1": "A4", "C2": "A4", "D1": "B1"}.get(name, ""))
    data = torch.load("../panel.pt", map_location="cpu", weights_only=True)
    rows = data["rows"]
    group = "A1" if name == "A1" else "A2" if arm.core else "A4"
    order = [(rows[k], m) for k, m in data["order"][group]]
    valid = [rows[k] for k in data["validation"]]
    steps = 30 if Path("../mode").read_text().strip() == "cycle30" else 10
    assert (
        len(order) == 16 * steps
        and len(valid) == 6
        and all(r["partition"] == "validation" for r in valid)
    )
    assert all(
        r["partition"] == "train" and r["eligible"] and (not arm.core or r["core"])
        for r, _ in order
    )
    torch.manual_seed(SEED)
    random.seed(SEED)
    model, tok, ev = build_arm(
        path,
        ["shared"] + (["taskH", "taskS", "taskY"] if arm.specialized else []),
        arm.rank,
        2 * arm.rank,
        0.05,
        MODULES,
        verbose=False,
    )

    class Subset:
        dim = 38 if arm.encoder == "descriptor" else 2048

        def __call__(self, r):
            return torch.tensor(r[arm.encoder]) if r[arm.encoder] is not None else None

    c = None
    if name == "D1":
        c = Critic(38)
        c.load_state_dict(
            torch.load("../critic.pt", weights_only=True, map_location="cpu")
        )
    engine = Engine(
        model,
        tok,
        arm,
        steps,
        Subset() if arm.encoder else None,
        c,
        data["negative"].get(name),
    )
    log(
        arm=name,
        panel=digest("../panel.pt"),
        parameters=sum(w.numel() for w in engine.params.values()),
        paths=ev["target_modules"],
    )

    if c is not None:
        log(critic_sha=digest("../critic.pt"))
        from sarsmith_model.compatibility import text_features
        from sarsmith_model.round2 import forward, encode

        model.eval()
        example = valid[0]
        x = next(encode(tok, example, arm, "Y"))
        _, h = forward(model, arm, x)
        penalty = c.penalty(text_features(example).cuda(), engine.head(h))
        penalty.backward()
        reach = sum(
            float(w.grad.norm())
            for k, w in engine.params.items()
            if "lora_" in k and w.grad is not None
        )
        assert reach > 0 and all(w.grad is None for w in c.parameters())
        log(critic_lora_gradient=reach)
        engine.opt.zero_grad(set_to_none=True)

    def evaluate():
        b = engine.evaluate([r for r, _ in order[:4]])
        log(step=engine.step, phase="fixed", loss=b.pop("loss"), **b)
        a = engine.evaluate(valid[:4])
        log(step=engine.step, phase="validation", loss=a.pop("loss"), **a)

    evaluate()
    for batch in batches(order):
        r = engine.batch(batch, True)
        log(
            phase="update",
            loss=r.pop("content"),
            ids=[(r["pair_uid"], m) for r, m in batch],
            peak=torch.cuda.max_memory_allocated(),
            **r,
        )
        if engine.step in (5, 10, 20) and engine.step < steps:
            evaluate()
    evaluate()
    assert engine.step == steps
    ck = scratch / "development_adapter.pt"
    ident = dict(arm=vars(arm), seed=SEED, panel=digest("../panel.pt"))
    fingerprint = engine.save(ck, ident, False)
    engine.load(ck, ident, False)
    log(checkpoint=str(ck), sha256=fingerprint, size=ck.stat().st_size)
    call = hf_call(model, tok, arm)
    for row, k in [(valid[0], 10), (valid[-1], 1), (valid[-2], 1)]:
        t = time.monotonic()
        doc = own("outputs", arm, row, fingerprint, call, k)
        elapsed = time.monotonic() - t
        log(
            generated=row["query_id"],
            seconds=elapsed,
            k=k,
            calls=len(doc["calls"]),
            ok=sum(x["status"] == "ok" for x in doc["attempts"]),
            tokens=sum(x["n_new_tokens"] for x in doc["calls"].values()),
        )
    log(done=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
