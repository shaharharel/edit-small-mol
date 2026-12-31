"""Bounded controlled-overfit rehearsal. One fresh process per ID."""

import os, sys, torch, time, json, shutil, random
from pathlib import Path
from sarsmith_model.backbone import build_arm
from sarsmith_model.round2 import *
from sarsmith_model.trainer import TrainConfig, build_optimizer
from sarsmith_model.compatibility import Critic, text_features
from torch.nn.utils import clip_grad_norm_


def log(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)


def main(arm, path, root):
    torch.manual_seed(SEED)
    random.seed(SEED)
    data = json.load(open("fixture.json"))
    train = data[32:48] if arm.core else data[:16]
    val = [r for r in data[16:32] if not arm.core or r["core"]]
    assert all(r["partition"] == "train" and r["eligible"] for r in train)
    assert all(r["partition"] == "validation" for r in val)
    if arm.name.startswith("C"):
        neg = json.load(open("negative.json"))[arm.name]
        assert neg and all(r["partition"] == "train" and r["eligible"] for r in neg)
        train = neg + train[len(neg) :]
    adapters = ["shared"] + (["task" + k for k in "HSY"] if arm.specialized else [])
    model, tok, ev = build_arm(
        path, adapters, arm.rank, arm.rank * 2, 0.05, MODULES, verbose=False
    )
    Path("evidence.json").write_text(json.dumps(ev, default=str))
    params = {k: p for k, p in model.named_parameters() if "lora_" in k}
    assert params and all(
        "lora_" in k or not p.requires_grad for k, p in model.named_parameters()
    )
    head = None
    if arm.encoder:
        head = heads(model.config.hidden_size, len(train[0][arm.encoder])).cuda()
        params.update({"head." + k: v for k, v in head.named_parameters()})
    weights = list(params.values())
    for w in weights:
        w.requires_grad_(True)
    opt, sched = build_optimizer(
        torch.nn.ParameterList(weights), TrainConfig(lr=3e-5, max_steps=10)
    )
    opt.param_groups[0]["foreach"] = False
    critic = None
    if arm.name == "D1":
        critic = Critic(len(train[0][arm.encoder]))
        critic.load_state_dict(
            torch.load("critic.pt", map_location="cpu", weights_only=True)
        )
        critic.cuda().eval().requires_grad_(False)
    frozen = {n: w._version for n, w in model.named_parameters() if "lora_" not in n}
    initial = {
        n: w.detach().float().norm().item()
        for n, w in params.items()
        if "lora_B" in n or "head" in n
    }

    def batch(rows):
        return [
            (r, x)
            for r in rows
            for x in encode(
                tok,
                r,
                arm,
                "".join(k for k in ("Y" if arm.name == "A1" else "HSY") if r[k]),
            )
        ]

    tr = batch(train)
    va = batch(val)
    Path("mask.json").write_text(json.dumps([x for _, x in tr]))
    log(
        arm=arm.name,
        parameters=sum(p.numel() for p in weights),
        train=len(tr),
        validation=len(va),
    )

    def run(b, update):
        model.train(update)
        extra = pen = 0.0
        active = 0
        den = counts([x for r, x in b])
        loss = {}
        a = 0.0
        opt.zero_grad(set_to_none=True)
        start = time.time()
        with torch.set_grad_enabled(update):
            for r, x in b:
                l, h = forward(model, arm, x)
                total = supervised(l, den)
                for k, z in l.items():
                    loss[k] = loss.get(k, 0.0) + float(z.detach().sum())
                if head is not None and h is not None:
                    pred = head(h)
                    aux = alignment(
                        pred, torch.tensor(r[arm.encoder], device="cuda"), arm.encoder
                    ) / denom(b)
                    total = total + 0.1 * aux
                    a += float(aux.detach())
                    if critic is not None:
                        c = critic.penalty(text_features(r).cuda(), pred) / denom(b)
                        total = total + 0.05 * c
                        pen += float(c.detach())
                if h is not None and "wrong" in r:
                    wrong = next(encode(tok, dict(r, S=r["wrong"]), arm, "Y"))
                    wl, _ = forward(model, arm, wrong)
                    hinge = margin(l["Y"].mean(), wl["Y"].mean()) / sum(
                        "wrong" in rr and xx["prefix"] is not None for rr, xx in b
                    )
                    total = total + 0.1 * hinge
                    active += int(hinge.item() > 0)
                    extra += float(hinge.detach())
                if update:
                    total.backward()
        result = {
            k: v / (len(b) if k == "E" else den[k] - len(b) if k == "F" else den[k])
            for k, v in loss.items()
        }
        lr = opt.param_groups[0]["lr"]
        if update:
            norm = float(clip_grad_norm_(weights, 1.0, error_if_nonfinite=True))
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        log(
            step=step,
            phase="update" if update else ("fixed" if b is tr else "validation"),
            loss=result,
            align=a,
            margin=extra,
            active=active,
            critic=pen,
            lr=lr,
            grad=norm if update else None,
            seconds=time.time() - start,
            peak=torch.cuda.max_memory_allocated(),
            tokens=sum(len(x["ids"]) for r, x in b),
        )

        return result, lr

    def denom(b):
        return sum(x["prefix"] is not None for _, x in b)

    step = 0
    model.eval()
    if head is not None:
        r, x = next((r, x) for r, x in tr if x["prefix"] is not None)
        j = x["prefix"] + 1
        other = dict(x, ids=x["ids"][:j] + [42] * (len(x["ids"]) - j))
        with torch.no_grad():
            u = forward(model, arm, x)[1]
            v = forward(model, arm, other)[1]
            diff = float((head(u) - head(v)).abs().max())
            log(prefix_error=float((u - v).abs().max()), prediction_error=diff)
            assert torch.equal(u, v) and diff == 0
        if critic is not None:
            _, h = forward(model, arm, x)
            c = critic.penalty(text_features(r).cuda(), head(h))
            c.backward()
            norm = sum(
                float(p.grad.norm())
                for k, p in params.items()
                if "lora_" in k and p.grad is not None
            )
            assert norm > 0 and all(p.grad is None for p in critic.parameters())
            log(critic_lora_gradient=norm)
            opt.zero_grad(set_to_none=True)
    log(
        frozen_dtypes=sorted(
            set(str(w.dtype) for n, w in model.named_parameters() if n in frozen)
        ),
        adapter_dtypes=sorted(set(str(w.dtype) for w in weights)),
    )
    assert all(
        w.dtype == torch.bfloat16
        for n, w in model.named_parameters()
        if n in frozen and w.is_floating_point()
    )

    def snapshot():
        assert shutil.disk_usage(root).free > 4 * 2**30
        path = root / "resume.pt"
        torch.save(
            dict(
                step=step,
                params={k: w.detach() for k, w in params.items()},
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                rng=torch.cuda.get_rng_state(),
                cpu=torch.get_rng_state(),
            ),
            root / "resume.tmp",
        )
        os.replace(root / "resume.tmp", path)
        return path

    def restore(path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        with torch.no_grad():
            for k, w in params.items():
                w.copy_(state["params"][k])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["rng"])
        opt.zero_grad(set_to_none=True)

    run(tr, False)
    run(va, False)
    for step in range(1, 11):
        if step == 6:
            mid = snapshot()
            before = run(tr, True)
            restore(mid)
            replay = run(tr, True)
            err = max(abs(before[0][k] - replay[0][k]) for k in before[0])
            log(resume_loss_max_delta=err, lr_equal=before[1] == replay[1])
            assert err < 1e-5 and before[1] == replay[1]
            mid.unlink()
        else:
            run(tr, True)
        if step == 5 and arm.specialized:
            mid = snapshot()
            inactive = {
                k: w.detach().cpu().clone()
                for k, w in params.items()
                if ".taskS." in k or ".taskY." in k
            }
            run([z for z in tr if z[1]["task"] == "H"], True)
            assert inactive and all(
                params[k].grad is None and torch.equal(params[k].detach().cpu(), w)
                for k, w in inactive.items()
            )
            log(isolated=len(inactive))
            restore(mid)
            mid.unlink()
        if step in (5, 10):
            run(tr, False)
            run(va, False)
    assert all(
        w._version == frozen[n] for n, w in model.named_parameters() if n in frozen
    )
    for adapter in adapters:
        moved = sum(
            int(w.detach().norm().item() != initial[n])
            for n, w in params.items()
            if "lora_B." + adapter + "." in n
        )
        log(adapter=adapter, updated=moved)
        assert moved
    if head is not None:
        assert any(
            w.detach().norm().item() != initial[n]
            for n, w in params.items()
            if n.startswith("head.")
        )
    p = root / "latest.pt"
    assert shutil.disk_usage(root).free > 5 * 2**30
    torch.save(
        dict(
            step=step,
            params={k: v.detach() for k, v in params.items()},
            opt=opt.state_dict(),
            schedule=sched.state_dict(),
            rng=torch.cuda.get_rng_state(),
        ),
        p.with_suffix(".tmp"),
    )
    os.replace(p.with_suffix(".tmp"), p)
    saved = torch.load(p, map_location="cpu", weights_only=True)
    assert all(
        torch.equal(saved["params"][k], v.detach().cpu()) for k, v in params.items()
    )
    log(checkpoint=str(p), size=p.stat().st_size)
    with torch.no_grad():
        for k, w in params.items():
            w.copy_(saved["params"][k])
    model.eval()
    model.gradient_checkpointing_disable()
    for r in [next(z for z in val if z["pattern"] == "GHS"), val[0]]:
        ctx = {}
        for req in ["Y"] if arm.name == "A1" else list("HSY") if arm.hier else ["HSY"]:
            route(model, arm, req)
            prompt_text = prompt(tok, r, req, ctx)
            x = tok(prompt_text, add_special_tokens=False, return_tensors="pt").to(
                "cuda"
            )
            start = time.time()
            with torch.no_grad():
                out = model.generate(
                    **x,
                    max_new_tokens=192 if req == "Y" else 512,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    top_k=0,
                    eos_token_id=IM_END_ID,
                    pad_token_id=151643,
                    use_cache=True,
                )
            tail = out[0, x.input_ids.shape[1] :]
            raw = tok.decode(tail, skip_special_tokens=False)
            log(
                pair=r["pair_uid"],
                task=req,
                prompt=prompt_text,
                raw=raw,
                tokens=len(tail),
                eos=int(tail[-1]) == IM_END_ID,
                seconds=time.time() - start,
            )
            if arm.hier:
                import re

                tag = FIELDS[req]
                hit = re.search("<" + tag + ">(.*?)</" + tag + ">", raw, re.S)
                if not hit:
                    break
                ctx[req] = hit[1]
    log(done=True)


if __name__ == "__main__":
    main(
        Arm(sys.argv[1], {"C1": "A4", "C2": "A4", "D1": "B1"}.get(sys.argv[1], "")),
        sys.argv[2],
        Path(sys.argv[3]),
    )
