"""Exercise the actual CLI trainer on real rows with a tiny CPU substitute backbone.
This tests orchestration, never generalization or pretrained chemistry."""

from pathlib import Path
from types import SimpleNamespace
import sys, torch, json, os
from transformers import Qwen2Config, Qwen2ForCausalLM
from sarsmith_model.backbone import add_fresh_adapter, load_tokenizer
from experiments.sarsmith_round2 import train
from sarsmith_model.round2 import IDS

torch.set_num_threads(3)
root = Path(sys.argv[1])
out = Path(sys.argv[2])
tok = load_tokenizer(
    str(
        next(
            Path.home().glob(
                ".cache/huggingface/hub/models--OpenDFM*/snapshots/b3b1d21*"
            )
        )
    )
)


def tiny(path, adapters, rank, alpha, dropout, modules, verbose=False):
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=4096,
            tie_word_embeddings=True,
        )
    ).requires_grad_(False)
    for name in adapters:
        model = add_fresh_adapter(model, name, modules, rank, alpha, dropout)
    return model, tok, dict(device="CPU", diagnostic_only=True)


train.build_arm = tiny
orig = train.plans
orders = {}


def bounded(rows, arm):
    key = "core" if arm.core else "direct" if arm.name == "A1" else "all"
    if key not in orders:
        orders[key] = orig(rows, arm)
    return orders[key]


train.plans = bounded
for arm in sys.argv[3:] or IDS:
    dest = out / arm
    if (dest / "complete.json").exists():
        continue
    args = SimpleNamespace(root=root, out=dest, name=arm, mode="rehearse", model="tiny")
    try:
        assert train.main(args) == 0
        state = json.loads((dest / "complete.json").read_text())
        assert (
            state["step"] == 10
            and train.digest(dest / "best.pt") == state["checkpoint"]
        )
        print("TRAINER_OK", arm, flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        print("TRAINER_FAILURE", arm, flush=True)
