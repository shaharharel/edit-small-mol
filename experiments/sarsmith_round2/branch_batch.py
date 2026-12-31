"""Development-only batching. Reuse the approved trajectory for branching and slot IDs."""

import time, torch
from batch_probe import Draw
from sarsmith_model.round2_decode import trajectory, LIMITS
from sarsmith_model.round2 import route, prompt, IM_END_ID


def branch(arm, rows, checkpoint, generate, width):
    assert 1 <= width <= 32 and len({r["query_id"] for r in rows}) == len(rows)
    cache = {}
    for _ in range(4):
        pending = {}

        def replay(v, task, ctx, seed):
            if seed in cache:
                key, value = cache[seed]
                assert key == (v, task, ctx)
                return value
            assert seed not in pending
            pending[seed] = (v, task, ctx)
            return dict(raw_text="")

        docs = [trajectory(arm, r, checkpoint, replay, 20) for r in rows]
        if not pending:
            return docs
        grouped = {}
        for seed, (v, t, c) in pending.items():
            grouped.setdefault(t, []).append((v, t, c, seed))
        for t, requests in grouped.items():
            requests.sort(
                key=lambda x: (
                    len(x[0]["X"]) + len(x[0]["G"]) + sum(map(len, x[2].values()))
                )
            )
            for i in range(0, len(requests), width):
                batch = requests[i : i + width]
                result = generate(batch)
                assert len(result) == len(batch)
                for (_, _, _, s), value in zip(batch, result):
                    cache[s] = (pending[s], value)
    raise RuntimeError("unresolved branch")


def backend(model, tok, arm, timing):
    model.eval()
    model.gradient_checkpointing_disable()

    @torch.inference_mode()
    def generate(batch):
        task = batch[0][1]
        assert all(t == task for v, t, c, s in batch)
        route(model, arm, task)
        prompts = [prompt(tok, v, t, c) for v, t, c, s in batch]
        encoded = [tok.encode(p, add_special_tokens=False) for p in prompts]
        n = max(map(len, encoded))
        if n + LIMITS[task] > model.config.max_position_embeddings:
            raise ValueError("overflow")
        x = torch.tensor(
            [[151643] * (n - len(z)) + z for z in encoded], device=model.device
        )
        mask = torch.tensor(
            [[0] * (n - len(z)) + [1] * len(z) for z in encoded], device=model.device
        )
        start = time.monotonic()
        ids = model.generate(
            input_ids=x,
            attention_mask=mask,
            do_sample=False,
            use_cache=True,
            max_new_tokens=LIMITS[task],
            eos_token_id=IM_END_ID,
            pad_token_id=151643,
            logits_processor=[Draw([s for v, t, c, s in batch], model.device)],
        )[:, n:].tolist()
        elapsed = time.monotonic() - start
        out = []
        for i, y in enumerate(ids):
            if IM_END_ID in y:
                y = y[: y.index(IM_END_ID) + 1]
            out.append(
                dict(
                    prompt=prompts[i],
                    raw_text=tok.decode(y, skip_special_tokens=False),
                    ids=y,
                    n_prompt_tokens=len(encoded[i]),
                    n_new_tokens=len(y),
                    hit_token_limit=y[-1] != IM_END_ID,
                    runtime=elapsed / len(batch),
                )
            )
        timing.append(
            dict(
                task=task,
                n=len(batch),
                seconds=elapsed,
                generated=sum(len(z["ids"]) for z in out),
                padded_prompt_tokens=n * len(batch) - sum(map(len, encoded)),
            )
        )
        return out

    return generate
