"""Shared training and evaluation logic for the Extended cohort."""

from dataclasses import asdict
from pathlib import Path
import json, os, hashlib, shutil, time, random, math
import torch, numpy as np
from .trainer import TrainConfig, build_optimizer
from .early_stopping import EarlyStopper, EarlyStopConfig
from .compatibility import Critic, text_features
from .round2 import (
    Arm,
    heads,
    alignment,
    margin,
    supervised,
    counts,
    encode,
    forward,
    chunks,
    padded,
    epoch,
    SEED,
)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(2**20):
            h.update(block)
    return h.hexdigest()


class Cache:
    def __init__(self, root, kind):
        self.root = Path(root)
        path = Path(root) / kind
        self.ident = json.loads((path / "ready.json").read_text())
        for file in ("cache.npy", "key.json", "scale.npz"):
            if digest(path / file) != self.ident[file]:
                raise ValueError("encoder cache identity")
        keys = json.loads((path / "key.json").read_text())
        if digest(Path(root) / "dataset/SHA256SUMS") != keys["data"]:
            raise ValueError("wrong training population")
        self.lookup = {x: i for i, x in enumerate(keys["keys"])}
        self.a = np.load(path / "cache.npy", mmap_mode="r")
        with np.load(path / "scale.npz") as z:
            self.mu, self.sd = z["mu"], z["sd"]
        self.dim = len(self.mu)

    def __call__(self, r):
        x, y = (self.lookup.get(r[k]) for k in ("canonX", "canonY"))
        if x is None or y is None:
            return None
        a = (self.a[y] - self.a[x] - self.mu) / self.sd
        return torch.tensor(a, dtype=torch.float32) if np.isfinite(a).all() else None


def atomic_save(path, state, required):
    if shutil.disk_usage(path.parent).free < required:
        raise OSError("checkpoint reserve")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return digest(path)


def batches(order, n=16):
    for i in range(0, len(order), n):
        yield order[i : i + n]


def plans(rows, arm):
    return [epoch(rows, arm, e) for e in range(5)]


def choose(scores, critic_allowed=False):
    def key(name):
        r = scores[name]
        if r["panel"] != "validation" or r["queries"] != 308 or r["k"] != 10:
            raise ValueError("selection panel")
        return (-r["alternative_hits"], -r["exact_hits"], r["product_nll"], name)

    c = min(["A4", "A5"], key=key)
    valid = []
    for name in ("B1", "B2", "B3", "B4"):
        if name not in scores:
            continue
        base = "A5" if Arm(name).hier else "A4"
        b, a = key(name), key(base)
        if b[0] < a[0] and b[1] <= a[1]:
            valid.append(name)
    d = (
        min(valid, key=key)
        if len(scores.keys() & {"B1", "B2", "B3", "B4"}) == 4
        and valid
        and critic_allowed
        else None
    )
    return dict(C1=c, C2=c, D1=d)


class Engine:
    def __init__(
        self,
        model,
        tok,
        arm,
        horizon,
        cache=None,
        critic=None,
        negative=None,
        align=0.1,
        margin_weight=0.1,
        critic_weight=0.05,
        paired=None,
    ):
        self.model, self.tok, self.arm, self.cache, self.critic = (
            model,
            tok,
            arm,
            cache,
            critic,
        )
        assert bool(arm.encoder) == (cache is not None)
        assert (critic is not None) == (arm.name == "D1")
        self.negative = negative or {}
        if arm.name.startswith("C") and not self.negative and paired is None:
            raise ValueError("missing verified negatives")
        self.paired=paired
        if paired is not None:
            assert paired.arm==arm and not negative and margin_weight>0
        self.coef = align, margin_weight, critic_weight
        self.device = model.device
        self.params = {k: w for k, w in model.named_parameters() if "lora_" in k}
        assert self.params and all(
            not w.requires_grad or n in self.params for n, w in model.named_parameters()
        )
        self.head = None
        if cache is not None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(SEED)
                self.head = heads(model.config.hidden_size, cache.dim).to(self.device)
            self.params.update(
                {"head." + k: v for k, v in self.head.named_parameters()}
            )
        self.bank=None
        if arm.name=="D3":
            from .jepa_contrast19 import Bank
            import pandas as pd
            data=pd.read_parquet(cache.root/'dataset/train.parquet')
            self.bank=Bank(data[data.eligible].to_dict('records'),cache)
        if arm.name=="D4":
            from .film import Film
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(SEED+1)
                change=Film(self.head,cache.dim,model.config.hidden_size,model.config.num_hidden_layers)
            change.layers.to(self.device)
            model.change=change
            self.params.update({'film.'+k:v for k,v in change.layers.named_parameters()})
        if arm.name == "D2":
            from .change_condition import Change
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(SEED+1)
                projection=torch.nn.Linear(cache.dim,model.config.hidden_size,bias=False)
                torch.nn.init.normal_(projection.weight,std=0.001)
            model.change=Change(self.head,projection.to(self.device))
            self.params["change.weight"]=projection.weight
        if critic is not None:
            critic.to(self.device).eval().requires_grad_(False)
        for w in self.params.values():
            w.requires_grad_(True)
        self.opt, self.scheduler = build_optimizer(
            torch.nn.ParameterList(self.params.values()),
            TrainConfig(lr=3e-5, max_steps=horizon),
        )
        self.opt.param_groups[0]["foreach"] = False
        self.stopper = EarlyStopper(
            EarlyStopConfig(max_epochs=5.0, patience_epochs=1.0)
        )
        self.best = math.inf
        self.step = 0

    def batch(self, group, update=False, e=0):
        start = time.monotonic()
        self.model.train(update)
        if update:
            self.opt.zero_grad(set_to_none=True)
        items = []
        for r, mask in group:
            if update and (r["partition"] != "train" or not r["eligible"]):
                raise ValueError("unsafe training record")
            if r["partition"] == "test":
                raise ValueError("test locked")
            for z in encode(self.tok, r, self.arm, mask, epoch_id=e):
                target = (
                    self.cache(r)
                    if self.cache is not None and z["prefix"] is not None
                    else None
                )
                wrong = (
                    self.negative.get(r["pair_uid"])
                    if update and z["prefix"] is not None
                    else None
                )
                items.append((r, z, target, wrong))
        den = counts([z for _, z, _, _ in items])
        nd = sum(t is not None for _, _, t, _ in items)
        nm = sum(bool(w) for _, _, _, w in items)
        sums = {}
        aux = hinge = pen = 0.0
        active = 0
        with torch.set_grad_enabled(update):
            for part in chunks(items, self.arm):
                outputs = padded(self.model, self.arm, [z for _, z, _, _ in part])
                subtotal = 0
                for (r, z, t, wrong), (l, h) in zip(part, outputs):
                    loss = supervised(l, den)
                    for k, v in l.items():
                        sums[k] = sums.get(k, 0.0) + float(v.detach().sum())
                    if t is not None:
                        pred = self.head(h)
                        a = self.bank.loss(pred,r,t,self.step)[0] if self.bank else alignment(pred, t.to(self.device), self.arm.encoder)
                        aux += float(a.detach())
                        if self.coef[0]:
                            loss = loss + self.coef[0] * a / nd
                        if self.critic is not None and self.coef[2]:
                            c = self.critic.penalty(
                                text_features(r).to(self.device), pred
                            )
                            loss = loss + self.coef[2] * c / nd
                            pen += float(c.detach())
                    if wrong:
                        assert wrong != r["S"] and r["S"]
                        bad = next(encode(self.tok, dict(r, S=wrong), self.arm, "Y"))
                        other, _ = forward(self.model, self.arm, bad)
                        term = margin(l["Y"].mean(), other["Y"].mean())
                        hinge += float(term.detach())
                        active += int(term.item() > 0)
                        loss = loss + self.coef[1] * term / nm
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite")
                    subtotal = subtotal + loss
                if update:
                    subtotal.backward()
                del outputs, subtotal, loss, l, h
        cf={}
        if update and self.paired is not None:
            sample=self.paired.sample(self.step)
            term,cf=self.paired.score(self.model,self.tok,sample,weight=self.coef[1])
            nm,hinge,active=1,cf['margin'],int(cf['active'])
        observed = self.opt.param_groups[0]["lr"]
        gn = None
        if update:
            gn = float(
                torch.nn.utils.clip_grad_norm_(
                    list(self.params.values()), 1.0, error_if_nonfinite=True
                )
            )
            self.opt.step()
            self.scheduler.step()
            self.step += 1
        den["E"] = len(items)
        den["F"] -= len(items)
        return dict(
            step=self.step,
            seconds=time.monotonic() - start,
            lr=observed,
            grad_norm=gn,
            counts=dict(den),
            nll=sums,
            content={k: sums[k] / den[k] for k in sums},
            **self.retrieval(),
            alignment_sum=aux,
            aligned=nd,
            margin_sum=hinge,
            paired=cf,
            negatives=nm,
            active=active,
            critic_sum=pen,
            records=len(group),
            tokens=sum(len(z["ids"]) for _, z, _, _ in items),
        )

    @torch.no_grad()
    def evaluate(self, rows, *, token_budget=1024):
        if token_budget not in (1024, 3072):
            raise ValueError("unsupported validation token budget")
        totals = {}
        ns = {}
        qs = {}
        items = []
        align = base = n = 0
        sum_pred = sq_pred = None
        start = time.monotonic()
        self.model.eval()
        for r in rows:
            if r["partition"] == "test":
                raise ValueError("test locked")
            fields = "".join(
                k for k in ("Y" if self.arm.name == "A1" else "HSY") if r[k]
            )
            items.extend((r, z) for z in encode(self.tok, r, self.arm, fields))
        for part in chunks(items, self.arm, token_budget):
            outputs = padded(self.model, self.arm, [z for _, z in part])
            for (r, z), (losses, h) in zip(part, outputs):
                for key, vals in losses.items():
                    totals[key] = totals.get(key, 0.0) + float(vals.sum())
                    ns[key] = ns.get(key, 0) + len(vals)
                if "Y" in losses:
                    qs.setdefault(r["query"], []).append(float(losses["Y"].mean()))
                    if self.head is not None:
                        d = self.cache(r)
                        if d is not None:
                            pred = self.head(h)
                            target = d.to(self.device)
                            if self.bank:
                                contrast,control=self.bank.loss(pred,r,d,0,controls=True)
                                align+=float(contrast)
                                base+=control
                            else:
                                align+=float(alignment(pred,target,self.arm.encoder))
                                base+=float(alignment(torch.zeros_like(pred),target,self.arm.encoder))
                            sum_pred = pred if sum_pred is None else sum_pred + pred
                            sq_pred = (
                                pred.square()
                                if sq_pred is None
                                else sq_pred + pred.square()
                            )
                            n += 1
        return dict(
            seconds=time.monotonic() - start,
            records=len(rows),
            queries=len(qs),
            tokens=ns,
            loss={k: v / ns[k] for k, v in totals.items()},
            query_y=sum(sum(v) / len(v) for v in qs.values()) / len(qs),
            **self.retrieval(),
            alignment=align / n if n else None,
            constant=base / n if n else None,
            aligned=n,
            variance=float((sq_pred / n - (sum_pred / n).square()).mean())
            if n
            else None,
        )

    def retrieval(self):
        if not self.bank or not self.bank.stats:return {}
        rows,self.bank.stats=self.bank.stats,[]
        return {'contrastive':{k:np.mean([x[k] for x in rows],axis=0).tolist() for k in rows[0]}}

    def save(self, path, identity, latest=True):
        state = dict(
            identity=identity,
            params={n: w.detach() for n, w in self.params.items()},
            step=self.step,
            best=self.best,
        )
        if latest:
            state.update(
                extended_due=getattr(self, "extended_due", False),
                opt=self.opt.state_dict(),
                schedule=self.scheduler.state_dict(),
                stop=self.stopper.state_dict(),
                cpu=torch.get_rng_state(),
                py=random.getstate(),
                gpu=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            )
        return atomic_save(
            path,
            state,
            sum(p.numel() * p.element_size() for p in self.params.values())
            * (4 if latest else 2)
            + 64 * 2**20,
        )

    def load(self, path, identity, latest=True):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (
            identity != state["identity"]
            or self.params.keys() != state["params"].keys()
        ):
            raise ValueError("resume identity mismatch")
        with torch.no_grad():
            for n, p in self.params.items():
                p.copy_(state["params"][n])
        self.step = state["step"]
        self.best = state["best"]
        if latest:
            self.extended_due = state.get("extended_due", False)
            self.opt.load_state_dict(state["opt"])
            self.scheduler.load_state_dict(state["schedule"])
            self.stopper.load_state_dict(state["stop"])
            torch.set_rng_state(state["cpu"])
            random.setstate(state["py"])
            if state["gpu"] is not None:
                torch.cuda.set_rng_state(state["gpu"])
