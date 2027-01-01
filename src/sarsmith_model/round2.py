"""Extended v1 experiment contracts. Sampling is global, partition after selection."""

import random, hashlib
from collections import defaultdict
from dataclasses import dataclass
from .backbone import IM_END_ID

IDS = "A1 A2 A3 A4 A5 A6 B1 B2 B3 B4 C1 C2 D1 D2 D3 D4".split()
SEED = 20261222
FIELDS = dict(H="hypothesis", S="strategy", Y="product")
MODULES = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()


def code(*args):
    return int.from_bytes(hashlib.sha256(repr(args).encode()).digest()[:8], "big")


def norm(s):
    return " ".join(s.casefold().split())


@dataclass(frozen=True)
class Arm:
    name: str
    base: str = ""

    def __post_init__(self):
        assert self.name in IDS
        if self.name.startswith("C"):
            assert self.base in ("A4", "A5")
        if self.name in ("D2","D3","D4"):
            assert self.base == "B3"
        if self.name == "D1":
            assert self.base in IDS[6:10]

    @property
    def mode(self):
        return self.base or self.name

    @property
    def hier(self):
        return self.mode in ("A3", "A5", "A6", "B3", "B4")

    @property
    def encoder(self):
        return dict(B1="descriptor", B2="graph", B3="descriptor", B4="graph").get(
            self.mode
        )

    @property
    def specialized(self):
        return self.name == "A6"

    @property
    def core(self):
        return self.name in ("A2", "A3")

    @property
    def rank(self):
        return 16 if self.specialized else 32


def epoch(rows, arm, e, seed=SEED):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        assert r["partition"] == "train" and r["eligible"]
        if arm.core and not r["core"]:
            continue
        for k in "HSY":
            if not r[k] or (arm.name == "A1" and k != "Y"):
                continue
            p = (r["X"], r["G"])
            key = (
                norm(r[k])
                if k != "Y"
                else p + (() if arm.name == "A1" else (r["H"], r["S"]))
            )
            variant = r["canonY"] if k == "Y" else p
            groups[k, key][variant].append(r)
    chosen = {}
    for k, g in sorted(groups):
        variants = groups[k, g]
        i = code(seed, k, g) + e
        v = sorted(variants)[i % len(variants)]
        items = sorted(
            variants[v], key=lambda r: (r["S" if k == "H" else "H"], r["pair_uid"])
        )
        r = items[(code(seed, k, g, v) + i // len(variants)) % len(items)]
        chosen.setdefault(r["pair_uid"], [r, ""])[1] += k
    out = list(chosen.values())
    random.Random(code(seed, e)).shuffle(out)
    return out


def prompt(tok, r, request, context, protocol="wave1-v4"):
    parts = [
        "Parent SMILES: " + r["X"],
        ("Objective: " + r["G"]) if r["G"] else "Parent-only optimization.",
    ]
    parts.extend(FIELDS[k] + ": " + context[k] for k in "HS" if context.get(k))
    if protocol == "wave1-v4":
        descriptions = {
            "H": "one short sentence explaining the chemical rationale",
            "S": "one short sentence specifying the edit",
            "Y": "one complete analogue SMILES",
        }
        parts.append(
            "Return only these XML elements in order. Supply actual content, no placeholders or lists."
        )
        for k in request:
            tag = FIELDS[k]
            parts.append(
                f"Open with <{tag}>, write {descriptions[k]}, then close with </{tag}>."
            )
    elif protocol == "extended-dev1":
        parts.append(
            "Return only these fields in order, with product as SMILES if requested: "
            + "".join("<%s>...</%s>" % (FIELDS[k], FIELDS[k]) for k in request)
        )
    elif protocol in ("validation-concise-v2", "validation-tags-v3"):
        instructions = {
            "H": "hypothesis (one short sentence explaining the chemical rationale)",
            "S": "strategy (one short sentence specifying the edit)",
            "Y": "product (one complete SMILES for the proposed analogue)",
        }
        parts.append(
            "Write only the following XML elements in this order. Fill each with actual content. Do not use placeholders or lists. "
            + "; ".join(instructions[k] for k in request)
            + "."
        )
        if protocol == "validation-tags-v3":
            parts.append(
                "Use literal XML tags around each answer. "
                + " ".join(
                    f"Open with <{FIELDS[k]}> and close with </{FIELDS[k]}>."
                    for k in request
                )
            )
    else:
        raise ValueError("unknown prompt protocol")
    return tok.apply_chat_template(
        [dict(role="user", content="\n".join(parts))],
        tokenize=False,
        add_generation_prompt=True,
    )


def encode(tok, r, arm, active, dropout=0.0, epoch_id=0):
    observed = "".join(k for k in ("Y" if arm.name == "A1" else "HSY") if r[k])
    assert active and set(active) <= set(observed)
    for req in list(active) if arm.hier else [observed]:
        ctx = {}
        if arm.hier:
            for k in observed[: observed.index(req)]:
                if (
                    random.Random(code(SEED, epoch_id, r["pair_uid"], req, k)).random()
                    >= dropout
                ):
                    ctx[k] = r[k]
        p = prompt(tok, r, req, ctx)
        ids = tok.encode(p, add_special_tokens=False)
        labels = ["-"] * len(ids)
        pos = None

        def add(s, label):
            a = tok.encode(s, add_special_tokens=False)
            assert a and IM_END_ID not in a
            ids.extend(a)
            labels.extend([label] * len(a))

        for k in req:
            tag = FIELDS[k]
            add("<" + tag + ">", "F")
            if k == "Y":
                pos = len(ids) - 1
            add(r[k], k if k in active else "-")
            add("</" + tag + ">", "F")
        ids.append(IM_END_ID)
        labels.append("E")
        if len(ids) > 2048:
            raise ValueError(("overflow", r["pair_uid"], len(ids)))
        yield dict(
            ids=ids,
            labels="".join(labels),
            prefix=pos if "Y" in active else None,
            task=req,
            prompt=p,
            pair=r["pair_uid"],
        )


def route(model, arm, task):
    if arm.specialized:
        model.base_model.set_adapter(["shared", "task" + task])


def forward(model, arm, item):
    import torch
    from torch.nn.functional import cross_entropy

    route(model, arm, item["task"])
    x = torch.tensor([item["ids"]], device=model.device)
    lm = model.get_base_model()
    h = lm.model(input_ids=x, use_cache=False).last_hidden_state[0]
    m = item["labels"][1:]
    ix = [j for j, k in enumerate(m) if k != "-"]
    logits = lm.lm_head(h[ix]).float()
    losses = cross_entropy(logits, x[0, [j + 1 for j in ix]], reduction="none")
    return {
        k: losses[[i for i, j in enumerate(ix) if m[j] == k]] for k in "HSYFE" if k in m
    }, None if item["prefix"] is None else h[item["prefix"]].float()


def supervised(losses, counts):
    return sum(
        v.sum() / counts["F" if k == "E" else k] for k, v in losses.items()
    ) / sum(counts[k] > 0 for k in "HSYF")


def counts(batch):
    from collections import Counter

    return Counter("".join(x["labels"] for x in batch).replace("E", "F"))


def heads(hidden, dim):
    from torch import nn

    return nn.Sequential(nn.Linear(hidden, 256), nn.SiLU(), nn.Linear(256, dim))


def alignment(pred, target, kind):
    from torch.nn import functional as f

    return (f.mse_loss if kind == "graph" else f.smooth_l1_loss)(pred, target)


def margin(correct_nll, wrong_nll):
    return (0.1 + correct_nll - wrong_nll).relu()


def chunks(items, arm, budget=640):
    """Right-pad only within an adapter route and a bounded token budget."""

    def route_key(x):
        return x[1]["task"] if arm.specialized else ""

    part = []
    for x in sorted(items, key=lambda x: (route_key(x), len(x[1]["ids"]))):
        if part and (
            route_key(part[0]) != route_key(x)
            or (len(part) + 1) * len(x[1]["ids"]) > budget
        ):
            yield part
            part = []
        part.append(x)
    if part:
        yield part


def padded(model, arm, items):
    import torch
    from torch.nn.functional import cross_entropy

    if arm.specialized and len({x["task"] for x in items}) != 1:
        raise ValueError("mixed adapter routes")
    route(model, arm, items[0]["task"])
    length = max(len(x["ids"]) for x in items)
    ids = torch.tensor(
        [x["ids"] + [151643] * (length - len(x["ids"])) for x in items],
        device=model.device,
    )
    mask = (
        torch.arange(length, device=model.device)[None, :]
        < torch.tensor([len(x["ids"]) for x in items], device=model.device)[:, None]
    )
    lm = model.get_base_model()
    source = {}
    inputs = dict(input_ids=ids)
    product = [i for i,x in enumerate(items) if x["prefix"] is not None]
    if arm.name == "D2" and product:
        pos = ids.new_tensor([items[i]["prefix"] for i in product])
        emb, before = model.change.inject(lm, ids, ids.new_tensor(product), pos)
        inputs = dict(inputs_embeds=emb)
        source = dict(zip(product,before))
    if arm.name=="D4" and product:
        h,before=model.change.train_forward(lm,ids,mask,items,product)
        source=dict(zip(product,before))
    else:
        h = lm.model(**inputs, attention_mask=mask.long(), use_cache=False).last_hidden_state
    indices = [
        (i, j, k)
        for i, x in enumerate(items)
        for j, k in enumerate(x["labels"][1:])
        if k != "-"
    ]
    rows, cols, labels = zip(*indices)
    rows = torch.tensor(rows, device=model.device)
    cols = torch.tensor(cols, device=model.device)
    loss = cross_entropy(
        lm.lm_head(h[rows, cols]).float(), ids[rows, cols + 1], reduction="none"
    )
    groups = [defaultdict(list) for x in items]
    for n, (i, j, k) in enumerate(indices):
        groups[i][k].append(n)
    return [
        (
            {k: loss[idx] for k, idx in groups[i].items()},
            source.get(i,h[i, x["prefix"]].float()) if x["prefix"] is not None else None,
        )
        for i, x in enumerate(items)
    ]
