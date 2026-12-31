"""Read-only auxiliary supervision audit, small CPU fixture or selected full checkpoint."""

from pathlib import Path
import json, torch, pandas as pd
import torch.nn.functional as F
from sarsmith_model.round2 import (
    Arm,
    encode,
    padded,
    counts,
    supervised,
    alignment,
    MODULES,
    heads,
)
from sarsmith_model.round2_training import Cache, digest
from sarsmith_model.backbone import add_fresh_adapter, build_arm, load_tokenizer


def probe(model, tok, arm, head, cache, rows):
    model.eval()
    head.eval()
    lora = [p for k, p in model.named_parameters() if "lora_" in k]
    for p in lora:
        p.requires_grad_(True)
    stats = []
    for r in rows:
        z = list(encode(tok, r, arm, "HSY"))
        idx = [i for i, item in enumerate(z) if item["prefix"] is not None]
        assert len(idx) == 1
        i = idx[0]
        item = z[i]
        pos = item["prefix"]
        assert (
            item["labels"][pos] == "F"
            and item["labels"][pos + 1] == "Y"
            and "Y" not in item["labels"][: pos + 1]
        )
        alt = list(
            encode(tok, dict(r, Y="CC" if r["Y"] != "CC" else "CN"), arm, "HSY")
        )[i]
        assert alt["prefix"] == pos and item["ids"][: pos + 1] == alt["ids"][: pos + 1]
        with torch.no_grad():
            h0 = padded(model, arm, [alt])[0][1]
        den = counts(z)
        ar = 0
        for j, t in enumerate(z):
            vals, h = padded(model, arm, [t])[0]
            ar = ar + supervised(vals, den)
            if j == i:
                assert torch.allclose(h0, h, atol=1e-4, rtol=1e-4)
                target = cache(r).to(h.device)
                pred = head(h)
                aux = alignment(pred, target, arm.encoder)
        ga = torch.autograd.grad(ar, lora, retain_graph=True)
        gb = torch.autograd.grad(aux, [*lora, *head.parameters()])
        norm = lambda g: torch.stack([p.float().square().sum() for p in g]).sum().sqrt()
        na, nb, nh = norm(ga), norm(gb[: len(lora)]), norm(gb[len(lora) :])
        dot = sum((x.float() * y.float()).sum() for x, y in zip(ga, gb))
        assert min(na, nb, nh) > 0
        stats.append(
            dict(
                arm=arm.name,
                pair_uid=r["pair_uid"],
                ar=float(na),
                aux=float(nb),
                head=float(nh),
                weighted_ratio=float(0.1 * nb / na),
                cos=float(dot / (na * nb)),
                pred_norm=float(pred.detach().norm()),
                target_norm=float(target.norm()),
                target_cos=float(F.cosine_similarity(pred.detach(), target, dim=0)),
            )
        )
    return stats


def fixture():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.set_num_threads(2)
    o = Path.home() / "Documents/SARsmith/round2"
    tok = load_tokenizer(
        str(
            next(
                (
                    Path.home()
                    / ".cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots"
                ).glob("b3b1d21*")
            )
        )
    )
    d = pd.read_parquet(o / "dataset/train.parquet")
    rows = d[d.eligible & d.core].sample(6, random_state=17).to_dict("records")
    stats = []
    for a in ["B1", "B2", "B3", "B4"]:
        arm = Arm(a)
        cache = Cache(o, arm.encoder)
        torch.manual_seed(17)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=len(tok),
                hidden_size=48,
                intermediate_size=96,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
            )
        )
        model.requires_grad_(False)
        model = add_fresh_adapter(
            model, "shared", MODULES, arm.rank, 2 * arm.rank, 0.05
        )
        head = heads(48, cache.dim)
        stats.extend(probe(model, tok, arm, head, cache, rows))
    df = pd.DataFrame(stats)
    df.to_csv(o / "wave1/fixture_gradients.csv", index=False)
    print(df.groupby("arm")[["ar", "aux", "weighted_ratio", "cos"]].mean())


if __name__ == "__main__":
    fixture()
