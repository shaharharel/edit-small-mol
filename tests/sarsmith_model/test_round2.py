import pytest, torch, itertools
from sarsmith_model.round2 import *
from sarsmith_model.compatibility import Critic, text_features
from sarsmith_model.trainer import build_optimizer, TrainConfig


class Tok:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def encode(self, s, **kwargs):
        return list(map(ord, s))


def row(i):
    return dict(
        partition="train",
        eligible=True,
        core=True,
        pair_uid=str(i),
        X="N" * ((i // 3) % 2 + 1),
        G="objective",
        H="Proposal  A" if i % 2 else "proposal a",
        S="strategy " + str(i % 2),
        Y="C" * (i % 3 + 1),
        canonY="C" * (i % 3 + 1),
    )


@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=3)))
def test_masks(flags):
    r = row(0)
    for k, b in zip("GHS", flags):
        if not b:
            r[k] = ""
    active = "".join(k for k in "HSY" if r[k])
    for name in IDS:
        a = Arm(name, {"C1": "A4", "C2": "A5", "D1": "B4"}.get(name, ""))
        batch = list(encode(Tok(), r, a, "Y" if name == "A1" else active))
        for x in batch:
            assert len(x["labels"]) == len(x["ids"]) <= 2048
            assert x["labels"].endswith("E") and x["labels"][
                : len(x["prompt"])
            ] == "-" * len(x["prompt"])
            for k in "HSY":
                assert x["labels"].count(k) == (len(r[k]) if k in x["task"] else 0)
            if "Y" in x["task"]:
                assert x["prefix"] + 1 == x["labels"].index("Y")
            assert ("Objective:" in x["prompt"]) == flags[0]


def test_cap():
    rows = list(map(row, range(6)))
    seen = set()
    for e in range(3):
        order = epoch(rows, Arm("A4"), e)
        assert order == epoch(rows[::-1], Arm("B3"), e)
        merged = sum([order[i::3] for i in range(3)], [])
        assert len({r["pair_uid"] for r, m in merged}) == len(order)
        assert (
            sum("H" in m for _, m in merged) == 1
            and sum("S" in m for _, m in merged) == 2
        )
        assert epoch(rows, Arm("A1"), e) == epoch(rows, Arm("A1"), e)
        seen.update((r["X"], r["Y"]) for r, m in epoch(rows, Arm("A1"), e) if "Y" in m)
    assert len(seen) == 6


def test_inactive_and_drop():
    x = next(encode(Tok(), row(0), Arm("A4"), "Y"))
    assert "H" not in x["labels"] and "S" not in x["labels"]
    y = next(encode(Tok(), row(0), Arm("A5"), "Y", 1.0))
    assert "strategy 0" not in y["prompt"] and "objective" in y["prompt"]
    with pytest.raises(ValueError):
        list(encode(Tok(), dict(row(0), X="C" * 2100), Arm("A4"), "Y"))


def test_gradient():
    x = torch.tensor([0.2, 0.3], requires_grad=True)
    margin(x[0], x[1] - 0.1).backward()
    assert x.grad.tolist() == [1.0, -1.0]
    c = Critic(4).requires_grad_(False)
    h = torch.randn(4, requires_grad=True)
    assert torch.equal(text_features(row(0)), text_features(dict(row(0), Y="unseen")))
    c.penalty(text_features(row(0)), h).backward()
    assert h.grad.norm() > 0 and all(p.grad is None for p in c.parameters())


def test_denominators():
    b = [{"labels": "-FFHHE"}, {"labels": "-FYYYE"}]
    assert (
        supervised(
            {
                "F": torch.ones(3),
                "H": torch.ones(2),
                "Y": torch.ones(3),
                "E": torch.ones(2),
            },
            counts(b),
        )
        == 1
    )


def test_resume(tmp_path):
    model = torch.nn.Linear(2, 1)

    def setup():
        return build_optimizer(model, TrainConfig(max_steps=10, lr=3e-5))

    opt, sch = setup()

    def step():
        opt.zero_grad()
        loss = model(torch.randn(1, 2)).square().sum()
        loss.backward()
        opt.step()
        sch.step()
        return loss.item(), sch.get_last_lr()

    step()
    p = tmp_path / "s.pt"
    torch.save(
        (model.state_dict(), opt.state_dict(), sch.state_dict(), torch.get_rng_state()),
        p,
    )
    ref = [step() for _ in range(3)]
    m, o, s, r = torch.load(p, weights_only=True)
    model.load_state_dict(m)
    opt, sch = setup()
    opt.load_state_dict(o)
    sch.load_state_dict(s)
    torch.set_rng_state(r)
    assert [step() for _ in range(3)] == ref


@pytest.mark.parametrize("name,calls", [("A1", 10), ("A4", 10), ("A5", 25), ("A6", 25)])
def test_autonomous(name, calls, tmp_path):
    from sarsmith_model.round2_decode import own

    seen = []

    def backend(v, t, c, s):
        assert set(v) == {"X", "G"} and all(a == "predicted" for a in c.values())
        seen.append(s)
        return dict(
            raw_text="".join(f"<{FIELDS[k]}>predicted</{FIELDS[k]}>" for k in t)
        )

    r = dict(row(0), query_id="q")
    first = own(tmp_path, Arm(name), r, "ck1", backend, 5)
    second = own(tmp_path, Arm(name), r, "ck1", backend, 10)
    assert first["attempts"] == second["attempts"][:5]
    assert len(seen) == len(set(seen)) == calls
    with pytest.raises(ValueError):
        own(tmp_path, Arm(name), r, "ck2", backend)


def test_malformed_no_backfill(tmp_path):
    from sarsmith_model.round2_decode import own

    r = dict(row(0), query_id="q")
    bad = own(tmp_path, Arm("A5"), r, "a", lambda *a: dict(raw_text="error"))
    assert (
        len(bad["attempts"]) == 10
        and len(bad["calls"]) == 5
        and all(x["status"] == "plan_malformed" for x in bad["attempts"])
    )


@pytest.mark.parametrize("name", IDS)
def test_real_transformer_roundtrip(name, tmp_path, real_tok, tiny_model):
    from sarsmith_model.backbone import add_fresh_adapter
    from sarsmith_model.round2_training import Engine

    torch.set_num_threads(2)
    arm = Arm(name, {"C1": "A4", "C2": "A5", "D1": "B1"}.get(name, ""))
    tiny_model.requires_grad_(False)
    for adapter in ["shared"] + (
        ["taskH", "taskS", "taskY"] if arm.specialized else []
    ):
        tiny_model = add_fresh_adapter(
            tiny_model, adapter, MODULES, arm.rank, 2 * arm.rank, 0.05
        )

    class Fake:
        dim = 4

        def __call__(self, r):
            return torch.ones(4)

    en = Engine(
        tiny_model,
        real_tok,
        arm,
        10,
        Fake() if arm.encoder else None,
        Critic(4) if name == "D1" else None,
        {"0": "exchange"} if name.startswith("C") else None,
    )
    batch = [(row(0), "Y" if name == "A1" else "HSY")]
    output = en.batch(batch, True)
    assert output["grad_norm"] > 0
    en.save(tmp_path / "resume.pt", "match")
    after = en.batch(batch, True)
    en.load(tmp_path / "resume.pt", "match")
    same = en.batch(batch, True)
    assert after["lr"] == same["lr"] and after["content"] == same["content"]
    assert after["grad_norm"] == same["grad_norm"]
    with pytest.raises(ValueError):
        en.load(tmp_path / "resume.pt", "other")


def test_padded_matches_unpadded(real_tok, tiny_model):
    from sarsmith_model.backbone import add_fresh_adapter

    tiny_model.requires_grad_(False)
    model = add_fresh_adapter(tiny_model, "shared", MODULES, 32, 64, 0.05).eval()
    arm = Arm("B1")
    xs = [
        next(encode(real_tok, r, arm, "Y"))
        for r in [row(0), dict(row(1), H="", S="", X="CCCCCCCCCC")]
    ]
    losses = padded(model, arm, xs)
    for x, (a, h) in zip(xs, losses):
        b, j = forward(model, arm, x)
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(h, j, atol=2e-5, rtol=1e-5)
