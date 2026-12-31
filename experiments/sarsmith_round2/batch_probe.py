"""Development only. Same-task, same-prompt batches with independent generator state."""

import torch, time, sys, json
from transformers import (
    TemperatureLogitsWarper,
    TopPLogitsWarper,
    Qwen2Config,
    Qwen2ForCausalLM,
)
from sarsmith_model.round2 import code, SEED


class Draw:
    def __init__(self, seeds, device):
        if len(set(seeds)) != len(seeds):
            raise ValueError("duplicate candidate")
        self.generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
        self.temp = TemperatureLogitsWarper(0.8)
        self.p = TopPLogitsWarper(0.95)

    def __call__(self, input_ids, scores):
        logits = self.p(input_ids, self.temp(input_ids, scores))
        probs = logits.softmax(dim=-1)
        chosen = torch.stack(
            [
                torch.multinomial(row, 1, generator=g)
                for row, g in zip(probs, self.generators)
            ]
        )
        return torch.full_like(scores, -torch.inf).scatter_(1, chosen, 0.0)


@torch.inference_mode()
def sample(model, ids, seeds, n):
    # Diagnostic only. The stochastic processor makes exactly one nucleus draw
    # per sequence, before the native selector reads its one finite entry.
    x = ids.expand(len(seeds), -1)
    return model.generate(
        x,
        attention_mask=torch.ones_like(x),
        max_new_tokens=n,
        do_sample=False,
        logits_processor=[Draw(seeds, x.device)],
        use_cache=True,
    )[:, x.shape[1] :]


def run():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=4096,
            hidden_size=64,
            intermediate_size=192,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=0,
            eos_token_id=None,
        )
    ).eval()
    x = torch.randint(1, 4096, (1, 120))
    seeds = [code(SEED, "synthetic", "Y", i) % 2**63 for i in range(8)]
    sample(model, x, seeds[:1], 4)
    for b in (1, 2, 4, 8):
        results = []
        for _ in range(3):
            t = time.monotonic()
            result = torch.cat(
                [
                    sample(model, x, seeds[j : j + b], 32)
                    for j in range(0, len(seeds), b)
                ]
            )
            results.append(time.monotonic() - t)
        if b == 1:
            ref = result
        print(
            json.dumps(
                dict(
                    device="cpu",
                    toy=True,
                    batch=b,
                    tokens_per_second=256 / sorted(results)[1],
                    identical_slots=int((result == ref).all(dim=1).sum()),
                    slots=len(seeds),
                )
            )
        )
        assert torch.equal(result, ref)
    assert torch.equal(sample(model, x, seeds[::-1], 32).flip(0), ref)
    for i, seed in enumerate(seeds):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            original = model.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=32,
                do_sample=True,
                temperature=0.8,
                top_k=0,
                top_p=0.95,
                use_cache=True,
            )
            assert torch.equal(original[0, -32:], ref[i])
    print("serial HF draw and reversed batch parity passed")


if __name__ == "__main__":
    run()
