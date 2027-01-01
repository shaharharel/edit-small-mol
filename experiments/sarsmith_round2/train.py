"""Integrated trainer. Bounded rehearsal or fail-closed approved release."""

from pathlib import Path
import json, argparse, sys, time, signal, random, math, os, hashlib, fcntl
import torch, pandas as pd
from sarsmith_model.round2 import Arm, SEED, MODULES, IDS, norm, code
from sarsmith_model.round2_training import Engine, Cache, plans, batches, digest
from sarsmith_model.compatibility import Critic
from sarsmith_model.backbone import build_arm


def monitor_due(step, end=False):
    return step in (10, 30, 60) or (step > 0 and step % 100 == 0) or end


def verify(root, training=False):
    for line in (root / "dataset/SHA256SUMS").read_text().splitlines():
        h, n = line.split()
        if training and n not in {"train.parquet", "validation.parquet"}:
            continue
        if digest(root / "dataset" / n) != h:
            raise ValueError(n)


def resolve(root, name, mode):
    matrix = Path(__file__).with_name("matrix.json")
    if mode == "rehearse":
        return Arm(name, {"C1": "A4", "C2": "A4", "D1": "B1"}.get(name, "")), {}
    # No release material is created by this program.
    doc = json.loads((root / "approved.json").read_text())
    if (
        doc.get("approved") is not True
        or doc["matrix"] != digest(matrix)
        or doc["population"] != digest(root / "dataset/SHA256SUMS")
    ):
        raise PermissionError("no matching approval")
    for file, h in doc["implementation"].items():
        if digest(file) != h:
            raise PermissionError(file)
    if not doc["implementation"] or doc.get("prompt") != "wave1-v4":
        raise PermissionError("implementation identity")
    if name not in doc["generators"]:
        raise PermissionError(name)
    if name == "D1" and not doc["critic_pass"]:
        raise PermissionError("critic gate")
    return Arm(name, doc["generators"][name].get("base", "")), doc


def main(args):
    root = Path(args.root)
    out = Path(args.out)
    arm, release = resolve(root, args.name, args.mode)
    dev = args.mode == "rehearse"
    verify(root, training=True)
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "complete.json").exists():
        raise RuntimeError("already complete")

    def log(event, **kw):
        record = json.dumps(dict(event=event, wall=time.time(), **kw), allow_nan=False)
        with (out / "events.jsonl").open("a") as f:
            print(record, file=f, flush=True)
        print(record, flush=True)

    t, v = [
        pd.read_parquet(root / "dataset" / (s + ".parquet"))
        for s in ("train", "validation")
    ]
    train = t[t.eligible & (t.core if arm.core else True)].to_dict("records")
    common = v[v.core].to_dict("records")
    assert len(common) == 1124 and len(set(r["query"] for r in common)) == 308
    ext = v[v.eligible & (v.G != "")].to_dict("records")
    parent = v[v.eligible & (v.G == "")].to_dict("records")
    diag = sorted(train, key=lambda r: code(SEED, r["pair_uid"]))[:64]
    budget = plans(train, arm)
    horizon = sum(math.ceil(len(x) / 16) for x in budget)
    if dev:
        horizon = 10
        common = common[:4]
        ext = ext[:4]
        diag = diag[:4]
        parent = parent[:4]
    neg = {}
    pools = {"C1": {}, "C2": {}}
    critic = None
    cache = Cache(root, arm.encoder) if arm.encoder else None
    paired=None
    if arm.name.startswith("C") and not dev:
        from sarsmith_model.paired_stream import PairedStream
        path=root/"reciprocal.jsonl"
        if arm.base!="A5" or digest(path)!=release["negative_hash"]:
            raise ValueError("unqualified counterfactual protocol")
        paired=PairedStream(arm,train,[json.loads(l) for l in path.read_text().splitlines()])
    elif arm.name.startswith("C"):
        path = root / "v3" / "pairs.jsonl"
        if not dev and digest(path) != release["negative_hash"]:
            raise ValueError("unreviewed negatives")
        for line in path.open():
            x = json.loads(line)
            if x["reason"] == "accepted" and not x["heldout"]:
                pools[x["mode"]].setdefault(x["anchor"], x["wrong"])
        neg = pools[arm.name]
    if arm.name == "D1":
        critic = Critic(cache.dim)
        path = root / "v3" / arm.encoder / "reciprocal.pt"
        if not dev and digest(path) != release["critic_hash"]:
            raise ValueError("critic revision")
        critic.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if not dev:
        from experiments.sarsmith_round2.runtime import check_runtime

        check_runtime(args.model, args.out, release, True, torch.cuda.get_device_name())
        if cache and cache.ident != release["encoders"][arm.encoder]:
            raise ValueError("encoder revision")
    identity = dict(
        mode=args.mode,
        arm=vars(arm),
        dataset=digest(root / "dataset/SHA256SUMS"),
        release=release,
        horizon=horizon,
    )
    torch.manual_seed(SEED)
    random.seed(SEED)
    model, tok, evidence = build_arm(
        args.model,
        ["shared"] + (["taskH", "taskS", "taskY"] if arm.specialized else []),
        arm.rank,
        arm.rank * 2,
        0.05,
        MODULES,
        verbose=False,
    )
    eng = Engine(model, tok, arm, horizon, cache, critic, neg,paired=paired)
    if not dev and arm.name[0] in "CD":
        from experiments.sarsmith_round2.strict_wave import Strict,EarlyStopConfig
        eng.stopper=Strict(EarlyStopConfig(max_epochs=5.,patience_epochs=1.,min_rel_improvement=0.))
    log(
        "startup",
        identity=identity,
        params=sum(p.numel() for p in eng.params.values()),
        epochs=[len(x) for x in budget],
        device=torch.cuda.get_device_name() if model.device.type == "cuda" else "cpu",
        evidence=evidence,
    )
    latest = out / "latest.pt"
    best = out / "best.pt"

    def extended_pass():
        log(
            "extended",
            step=eng.step,
            objective=eng.evaluate(ext),
            absent=eng.evaluate(parent),
        )
        marker = out / ("extended-%d.json" % eng.step)
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(step=eng.step)))
        os.replace(tmp, marker)

    if latest.exists():
        eng.load(latest, identity)
        log("resume", step=eng.step, lr=eng.scheduler.get_last_lr())
        if (
            getattr(eng, "extended_due", False)
            and not (out / ("extended-%d.json" % eng.step)).exists()
        ):
            extended_pass()
    stop = []
    signal.signal(signal.SIGUSR1, lambda *a: stop.append("time"))
    signal.signal(signal.SIGTERM, lambda *a: stop.append("termination"))

    def evaluate(e):
        c = eng.evaluate(common)
        fixed = eng.evaluate(diag)
        val = c["query_y"]
        status = eng.stopper.observe(val, e, is_trained=eng.step > 0)
        if eng.step and val < eng.best:
            eng.best = val
            log(
                "best", step=eng.step, score=val, sha256=eng.save(best, identity, False)
            )
        log(
            "evaluation",
            step=eng.step,
            epoch=e,
            common=c,
            diagnostic=fixed,
            gap=val - fixed["query_y"],
            status=status,
        )
        return status["should_stop"]

    if eng.step == 0:
        evaluate(0.0)
    n = 0
    finish = bool(eng.stopper.stopped_reason or eng.step >= horizon)
    for e, order in enumerate(budget):
        if finish:
            break
        if arm.name.startswith("C") and paired is None:
            sampled = {r["pair_uid"] for r, m in order if "Y" in m}
            available = {k: sampled & set(pools[k]) for k in pools}
            common_ids = available["C1"] & available["C2"]
            limit = min(map(len, available.values()))
            candidates = sorted(
                available[arm.name],
                key=lambda uid: (uid not in common_ids, code(SEED, e, uid)),
            )
            eng.negative = {k: neg[k] for k in candidates[:limit]}
            if dev:
                # Only the CPU rehearsal deliberately concentrates verified pairs.
                # Preserve every original row, mask and production ordering outside QA.
                order = sorted(
                    order, key=lambda item: item[0]["pair_uid"] not in eng.negative
                )
                if not eng.negative:
                    raise ValueError("no active counterfactuals for rehearsal")
            log(
                "negative_exposure",
                concentrated_for_rehearsal=dev,
                epoch=e + 1,
                available={k: len(z) for k, z in available.items()},
                matched_ids=len(common_ids),
                selected=sorted(eng.negative),
            )
        exposure = {
            k: set() for k in ("X", "G", "H", "S", "Y", "pair_uid", "query", "XGHSY")
        }
        seen = {k: 0 for k in "HSY"}
        for i, group in enumerate(batches(order)):
            n += 1
            for r, m in group:
                for k in exposure:
                    if k == "XGHSY":
                        exposure[k].add(tuple(r[c] for c in "XGHSY"))
                    elif k in ("H", "S", "Y"):
                        if k in m:
                            exposure[k].add(norm(r[k]) if k != "Y" else r["canonY"])
                            seen[k] += 1
                    elif r[k]:
                        exposure[k].add(r[k])
            if n <= eng.step:
                continue
            result = eng.batch(group, True, e)
            end = (i + 1) * 16 >= len(order)
            progress = e + min(1, (i + 1) * 16 / len(order))
            log(
                "train",
                epoch=progress,
                **result,
                exposure={k: len(v) for k, v in exposure.items()},
                presentations=seen,
                supervision=[(r["pair_uid"], m) for r, m in group],
                peak=torch.cuda.max_memory_allocated(),
            )
            monitor = monitor_due(n, end or n == horizon)
            if monitor:
                finish = evaluate(progress)
            eng.extended_due = end or n == horizon
            if monitor or stop or n % 10 == 0:
                log("checkpoint", step=n, sha256=eng.save(latest, identity))
            if eng.extended_due:
                if stop:
                    return 75
                extended_pass()
            if finish or n == horizon:
                break
            if stop:
                return 75
        if finish or n == horizon:
            break
    if not best.is_file():
        raise RuntimeError("missing best checkpoint")
    summary = dict(
        identity=identity,
        step=eng.step,
        reason=eng.stopper.stopped_reason or "budget",
        best=eng.best,
        checkpoint=digest(best),
    )
    tmp = out / "complete.tmp"
    tmp.write_text(json.dumps(summary))
    os.replace(tmp, out / "complete.json")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ["model", "root", "out"]:
        ap.add_argument("--" + key, required=True)
    ap.add_argument("--name", choices=IDS, required=True)
    ap.add_argument("--mode", choices=["rehearse", "production"], default="rehearse")
    sys.exit(main(ap.parse_args()))
