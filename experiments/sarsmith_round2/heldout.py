"""Independent reload and blinded schema QA on validation contexts unused in replay."""

import sys, json, torch
from pathlib import Path
from sarsmith_model.round2 import Arm, MODULES, SEED
from sarsmith_model.round2_training import Engine, digest, Critic
from sarsmith_model.backbone import build_arm
from sarsmith_model.round2_decode import own, hf_call


def prepare(root):
    import pandas as pd
    from sarsmith_model.round2_training import Cache
    from sarsmith_model.round2 import code

    d = torch.load(root / "panel30.pt", map_location="cpu", weights_only=True)
    exclude = {d["rows"][i]["query_id"] for i in d["validation"]}
    v = pd.read_parquet(root / "dataset/validation.parquet")
    v = v[v.core & v.eligible & ~v.prompt_group_M2.isin(exclude)]
    v = v.sort_values("pair_uid").drop_duplicates("prompt_group_M2")
    rows = sorted(
        v.to_dict("records"), key=lambda r: (len(r["X"]), code(SEED, r["pair_uid"]))
    )
    selected = [rows[int((i + 0.5) * len(rows) / 32)] for i in range(32)]
    for enc in ("descriptor", "graph"):
        cache = Cache(root, enc)
        for r in selected:
            r["query_id"] = r["prompt_group_M2"]
            delta = cache(r)
            r[enc] = None if delta is None else delta.tolist()
    torch.save(selected, root / "heldout.pt")


def check(name, path):
    src = Path("../../2a0b10900c") / name
    assert (src / "exit").read_text().strip() == "0"
    logs = [json.loads(x) for x in (src / "run.jsonl").read_text().splitlines()]
    ck = next(x for x in logs if "checkpoint" in x)
    assert logs[-1]["done"] and digest(Path(ck["checkpoint"])) == ck["sha256"]
    arm = Arm(name, {"C1": "A4", "C2": "A4", "D1": "B1"}.get(name, ""))
    assert name in ("C1", "A4", "C2", "B2", "B1", "D1")
    rows = torch.load("../heldout.pt", map_location="cpu", weights_only=True)
    assert len({r["query_id"] for r in rows}) == 32 and all(
        r["core"] and r["partition"] == "validation" for r in rows
    )
    model, tok, _ = build_arm(
        path, ["shared"], arm.rank, 2 * arm.rank, 0.05, MODULES, verbose=False
    )

    def cache(r):
        return None if r[arm.encoder] is None else torch.tensor(r[arm.encoder])

    cache.dim = 38 if arm.encoder == "descriptor" else 2048
    neg = torch.load(src.parent / "panel.pt", map_location="cpu", weights_only=True)[
        "negative"
    ].get(name)
    c = None
    if name == "D1":
        c = Critic(38)
        c.load_state_dict(
            torch.load(src / "critic.pt", map_location="cpu", weights_only=True)
        )
    engine = Engine(model, tok, arm, 30, cache if arm.encoder else None, c, neg)
    engine.load(
        ck["checkpoint"],
        dict(arm=vars(arm), seed=SEED, panel=digest(src.parent / "panel.pt")),
        False,
    )
    assert engine.step == 30
    print(
        json.dumps(
            dict(arm=name, source=ck["sha256"], fixture=digest(Path("../heldout.pt")))
        )
    )
    for budget in (1024, 3072):
        torch.cuda.reset_peak_memory_stats()
        res = engine.evaluate(rows, token_budget=budget)
        print(
            json.dumps(
                dict(
                    token_budget=budget, peak=torch.cuda.max_memory_allocated(), **res
                ),
                allow_nan=False,
            )
        )
    protocol = (
        "validation-concise-v2"
        if Path("../mode").read_text().strip() == "concise"
        else "extended-dev1"
    )
    if Path("../mode").read_text().strip() == "tags":
        protocol = "validation-tags-v3"
    call = hf_call(model, tok, arm, protocol)
    for row in rows[3::8]:
        doc = own("outputs", arm, row, ck["sha256"], call, 2, protocol)
        print(json.dumps(dict(generated=row["query_id"], k=len(doc["attempts"]))))
    print(json.dumps(dict(done=True)))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        check(*sys.argv[1:3])
