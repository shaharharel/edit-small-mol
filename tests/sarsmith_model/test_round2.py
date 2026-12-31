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


def test_ownership_and_storage(tmp_path, monkeypatch):
    import fcntl, shutil
    from sarsmith_model.round2_decode import own

    folder = tmp_path / "A1"
    folder.mkdir()
    r = dict(row(0), query_id="q")

    def forbidden(*a):
        raise AssertionError("should not generate")

    with (folder / "q.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            own(tmp_path, Arm("A1"), r, "a", forbidden)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=1))
    with pytest.raises(OSError):
        own(tmp_path, Arm("A1"), r, "a", forbidden)
    assert not (folder / "q.json").exists()


def test_gate_selection():
    from sarsmith_model.round2_training import choose

    scores = {
        k: dict(
            panel="validation",
            queries=308,
            k=10,
            alternative_hits=3,
            exact_hits=4,
            product_nll=0.33,
        )
        for k in ("A4", "A5", "B1", "B2", "B3", "B4")
    }
    scores["A5"]["product_nll"] = 0.32
    assert choose(scores, True) == dict(C1="A5", C2="A5", D1=None)
    scores["B2"]["alternative_hits"] = 5
    scores["B2"]["exact_hits"] = 3
    assert not choose(scores, True)["D1"]
    scores["B1"]["alternative_hits"] = 4
    assert choose(scores, True)["D1"] == "B1" and not choose(scores)["D1"]
    scores["A5"]["panel"] = "test"
    with pytest.raises(ValueError):
        choose(scores, True)


def test_a6_momentum_and_isolation(real_tok, tiny_model):
    from sarsmith_model.backbone import add_fresh_adapter
    from sarsmith_model.round2_training import Engine

    tiny_model.requires_grad_(False)
    for n in ("shared", "taskH", "taskS", "taskY"):
        tiny_model = add_fresh_adapter(tiny_model, n, MODULES, 16, 32, 0.05)
    en = Engine(tiny_model, real_tok, Arm("A6"), 10)
    en.opt.param_groups[0]["weight_decay"] = 0.1
    en.batch([(row(0), "HSY")], True)
    before = {n: w.detach().clone() for n, w in en.params.items()}
    en.batch([(row(1), "H")], True)
    for k in ("taskS", "taskY", "taskH", "shared"):
        diff = [
            not torch.equal(w, before[n])
            for n, w in en.params.items()
            if "." + k + "." in n
        ]
        assert diff and any(diff) == (k in ("taskH", "shared"))


def test_zero_align_equivalence(real_tok, tiny_model_factory):
    from sarsmith_model.backbone import add_fresh_adapter
    from sarsmith_model.round2_training import Engine

    class Cache:
        dim = 4

        def __call__(self, r):
            return torch.ones(4) if r["pair_uid"] == "0" else None

    values = []
    for name in ("A4", "B1"):
        model = tiny_model_factory().requires_grad_(False)
        model = add_fresh_adapter(model, "shared", MODULES, 32, 64, 0.05)
        eng = Engine(
            model, real_tok, Arm(name), 10, Cache() if name == "B1" else None, align=0.0
        )
        x = eng.batch([(row(0), "HSY"), (row(1), "Y")], True)
        assert x["aligned"] == int(name == "B1")
        values.append(
            (
                x["content"],
                x["grad_norm"],
                [
                    w.detach().clone()
                    for n, w in eng.params.items()
                    if n.startswith("base_model")
                ],
            )
        )
    assert values[0][:2] == values[1][:2]
    assert values[0][2] and all(
        torch.equal(a, b) for a, b in zip(values[0][2], values[1][2])
    )


def test_eval_and_no_test(real_tok, tiny_model):
    from sarsmith_model.backbone import add_fresh_adapter
    from sarsmith_model.round2_training import Engine

    tiny_model.requires_grad_(False)
    en = Engine(
        add_fresh_adapter(tiny_model, "shared", MODULES, 32, 64, 0.05),
        real_tok,
        Arm("A5"),
        20,
    )
    rows = [dict(row(i), query=str(i // 2), partition="validation") for i in range(3)]
    result = en.evaluate(rows)
    assert en.evaluate(rows, token_budget=3072)["query_y"] == pytest.approx(
        result["query_y"], abs=2e-5
    )
    with pytest.raises(ValueError):
        en.evaluate(rows, token_budget=0)
    ys = [en.batch([(r, "HSY")])["content"]["Y"] for r in rows]
    assert abs(result["query_y"] - ((ys[0] + ys[1]) / 2 + ys[2]) / 2) < 2e-5
    with pytest.raises(ValueError):
        en.evaluate([dict(rows[0], partition="test")])


def test_scheduler_limits(tmp_path):
    from experiments.sarsmith_round2.claims import Registry
    import sqlite3

    ledger = Registry(tmp_path / "qa.db")
    ids = list("abcdefghijklmnop")
    key, _ = ledger.reserve("a", "qualification", "A4", "checkpoint", ids, 0, 2)
    with pytest.raises(sqlite3.IntegrityError):
        ledger.reserve("biu", "qualification", "A4", "checkpoint", ids, 1, 3)
    for i in range(2, 10):
        ledger.reserve("biu", "qualification", "A4", "checkpoint", ids, i, i + 1)
    with pytest.raises(RuntimeError):
        ledger.reserve("biu", "qualification", "A4", "checkpoint", ids, 10, 11)
    proof = {"outputs_reconciled": True, "no_live_owner": True, "cause": "preempted"}
    for _ in range(2):
        ledger.transition(key, "submitted", {"job": "dev"})
        with pytest.raises(ValueError):
            ledger.transition(key, "active", {"observed_count": 0})
        ledger.transition(key, "active", {"observed_count": 1})
        ledger.transition(key, "failed", {"exit": 75})
        ledger.transition(key, "retry", proof)
    ledger.transition(key, "submitted", {"job": "dev"})
    ledger.transition(key, "failed", {"exit": 75})
    with pytest.raises(ValueError):
        ledger.transition(key, "retry", proof)
    ledger.transition(key, "abandoned", proof)
    ledger.reserve("b", "qualification", "A4", "checkpoint", ids, 0, 2)


def test_conditioning_dropout_real_rate():
    samples = []
    for i in range(2000):
        x = next(encode(Tok(), row(i), Arm("A5"), "Y", 0.1, epoch_id=3))
        samples.append("hypothesis: " not in x["prompt"])
        assert (
            "Parent SMILES: " in x["prompt"] and "Objective: objective" in x["prompt"]
        )
        assert x["labels"].count("Y") == len(row(i)["Y"])
    assert 0.075 < sum(samples) / len(samples) < 0.125
    for i in range(20):
        assert list(encode(Tok(), row(i), Arm("A4"), "HSY", 0.1)) == list(
            encode(Tok(), row(i), Arm("A4"), "HSY")
        )


def test_worker_loss_reproducible_ids(tmp_path):
    from sarsmith_model.round2_decode import own

    keys = []

    def flaky(v, t, c, s):
        keys.append(s)
        if len(keys) == 4:
            raise RuntimeError("preemption")
        return dict(raw_text="<product>CC</product>")

    r = dict(row(0), query_id="query")
    with pytest.raises(RuntimeError):
        own(tmp_path, Arm("A1"), r, "a", flaky)
    retry = own(tmp_path, Arm("A1"), r, "a", flaky)
    assert (
        keys[:4] == keys[4:8]
        and len({a["attempt_id"] for a in retry["attempts"]}) == 10
    )


def test_release_blocks_unapproved(tmp_path):
    from experiments.sarsmith_round2.train import resolve

    with pytest.raises((FileNotFoundError, PermissionError)):
        resolve(tmp_path, "A4", "production")
    assert resolve(tmp_path, "C1", "rehearse")[0].base == "A4"


def test_mixed_splits_rejected():
    data = [row(0), dict(row(1), partition="validation")]
    with pytest.raises(AssertionError):
        epoch(data, Arm("B1"), 0)


@pytest.mark.parametrize("name", ["A1", "A4", "A5"])
def test_saved_generation_audit(real_tok, name):
    from experiments.sarsmith_round2.infer import verify_saved
    from sarsmith_model.round2_decode import trajectory

    arm = Arm(name)
    example = dict(row(1), query_id="q")

    def call(v, t, c, s):
        x = prompt(real_tok, v, t, c)
        raw = "".join(f"<{FIELDS[f]}>CC</{FIELDS[f]}>" for f in t)
        ids = real_tok.encode(raw, add_special_tokens=False) + [IM_END_ID]
        return dict(
            prompt=x,
            raw_text=real_tok.decode(ids, skip_special_tokens=False),
            ids=ids,
            n_new_tokens=len(ids),
            n_prompt_tokens=len(real_tok.encode(x, add_special_tokens=False)),
            hit_token_limit=False,
            runtime=1.0,
        )

    d = trajectory(arm, example, "abc", call, 10)
    verify_saved(d, arm, example, "abc", real_tok, 10)
    with pytest.raises(ValueError):
        verify_saved(d, arm, dict(example, X="C1CC1"), "abc", real_tok, 10)
    d["attempts"][0]["status"] = "edited"
    with pytest.raises(ValueError):
        verify_saved(d, arm, example, "abc", real_tok, 10)


def test_release_runtime_enforces_pins(tmp_path, monkeypatch):
    import json
    from experiments.sarsmith_round2 import runtime

    pins = json.loads(
        runtime.Path(runtime.__file__).with_name("runtime.json").read_text()
    )
    device = "NVIDIA A100-SXM4-40GB"
    release = dict(weights=pins["weights"], reviewed_devices=[device, "NVIDIA H100"])
    with pytest.raises(PermissionError):
        runtime.check_runtime(tmp_path, tmp_path, release, True, "NVIDIA H100")
    with pytest.raises(PermissionError):
        runtime.check_runtime(
            tmp_path, tmp_path, dict(release, weights={}), True, device
        )
    with pytest.raises(PermissionError):
        runtime.check_runtime(
            tmp_path, tmp_path, release, True, device, lambda k: "incorrect"
        )
    monkeypatch.setattr(runtime, "digest", lambda p: pins["weights"][p.name])
    from types import SimpleNamespace

    monkeypatch.setattr(
        runtime.shutil, "disk_usage", lambda p: SimpleNamespace(free=2**31)
    )
    with pytest.raises(OSError):
        runtime.check_runtime(
            tmp_path, tmp_path, release, True, device, pins["packages"].get
        )
    runtime.check_runtime(
        tmp_path, tmp_path, release, False, device, pins["packages"].get
    )


@pytest.mark.parametrize("version", ["validation-concise-v2", "validation-tags-v3"])
def test_validation_prompt_cannot_enter_test(real_tok, version):
    from sarsmith_model.round2_decode import trajectory

    r = dict(row(1), query_id="v", partition="test")
    with pytest.raises(ValueError):
        trajectory(Arm("A4"), r, "id", None, 1, version)
    p = prompt(real_tok, r, "HSY", {}, version)
    assert "..." not in p and "SMILES" in p
    assert p != prompt(real_tok, r, "HSY", {})


def test_wave1_schedule():
    from experiments.sarsmith_round2.train import monitor_due

    assert [n for n in range(1, 302) if monitor_due(n, n in (98, 196, 294))] == [
        10,
        30,
        60,
        98,
        100,
        196,
        200,
        294,
        300,
    ]


@pytest.mark.parametrize("name", IDS)
def test_wave1_prompt(real_tok, name):
    arm = Arm(name, dict(C1="A4", C2="A4", D1="B1").get(name, ""))
    for h, s in itertools.product([True, False], repeat=2):
        r = dict(
            row(1), H="real hypothesis" if h else "", S="real strategy" if s else ""
        )
        fields = "".join(k for k in ("Y" if name == "A1" else "HSY") if r[k])
        for z in encode(real_tok, r, arm, fields):
            assert "..." not in z["prompt"] and "actual content" in z["prompt"]
            assert len(z["ids"]) == len(z["labels"]) <= 2048
            for k in "HSY":
                expected = k in z["task"]
                assert ("<" + FIELDS[k] + ">" in z["prompt"]) == expected
                assert ("</" + FIELDS[k] + ">" in z["prompt"]) == expected
                assert (k in z["labels"]) == expected
                if expected:
                    assert [
                        i for i, l in zip(z["ids"], z["labels"]) if l == k
                    ] == real_tok.encode(r[k], add_special_tokens=False)
