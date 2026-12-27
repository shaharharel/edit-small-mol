"""Does this adapter belong to THIS base model? Geometry, not filename or metadata.

A correctly-named adapter directory says nothing about which model it was trained for.
Concretely, on BIU a cluster-wide search for adapters returned exactly one hit --
``run-t4c-g48/adapter_t4c`` -- which is a 4-layer, hidden-size-256 toy saved by a GPU
test's reload check. It has ``adapter_config.json`` and ``adapter_model.safetensors``,
and ``scripts/ops/check_adapter_trained.py`` reports ``TRAINED`` on it at exit 0,
because its lora_B really is non-zero. That tool answers "is this the identity map?",
which is a different question from "is this the right model's adapter?".

Its ``base_model_name_or_path`` is ``None``, so the adapter's own metadata cannot
answer it either. The tensors can: lora_B output dimensions and the layer index range
are fixed by the base model's architecture.

Exit codes
    0  CONSISTENT with the given base model
    3  MISMATCH -- shapes or layer count cannot belong to this base model
    4  CANNOT DECIDE -- missing files, or no recognisable lora tensors
"""
import argparse
import json
import os
import re
import sys

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
# projection -> (expected lora_B rows) given the base config
def expected_out_dim(name, hidden, inter, n_heads, n_kv):
    head_dim = hidden // n_heads
    if ".q_proj." in name or ".o_proj." in name:
        return hidden
    if ".k_proj." in name or ".v_proj." in name:
        return n_kv * head_dim
    if ".gate_proj." in name or ".up_proj." in name:
        return inter
    if ".down_proj." in name:
        return hidden
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapter_dir")
    ap.add_argument("base_model_dir")
    a = ap.parse_args()

    af = os.path.join(a.adapter_dir, "adapter_model.safetensors")
    bc = os.path.join(a.base_model_dir, "config.json")
    for p in (af, bc):
        if not os.path.exists(p):
            print(f"CANNOT DECIDE: missing {p}")
            return 4
    try:
        from safetensors import safe_open
    except ImportError:
        print("CANNOT DECIDE: safetensors is not importable in this interpreter")
        return 4

    cfg = json.load(open(bc))
    hidden = cfg["hidden_size"]
    layers = cfg["num_hidden_layers"]
    inter = cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    print(f"base: {a.base_model_dir}")
    print(f"  model_type={cfg.get('model_type')} hidden={hidden} layers={layers} "
          f"inter={inter} heads={n_heads} kv={n_kv}")

    bad, checked, max_layer, in_dims = [], 0, -1, set()
    with safe_open(af, framework="pt") as fh:
        keys = list(fh.keys())
        for k in keys:
            m = LAYER_RE.search(k)
            if m:
                max_layer = max(max_layer, int(m.group(1)))
            if "lora_B" in k:
                exp = expected_out_dim(k, hidden, inter, n_heads, n_kv)
                if exp is None:
                    continue
                got = tuple(fh.get_tensor(k).shape)[0]
                checked += 1
                if got != exp:
                    bad.append((k, got, exp))
            elif "lora_A" in k:
                in_dims.add(tuple(fh.get_tensor(k).shape)[1])

    print(f"adapter: {a.adapter_dir}")
    print(f"  tensors={len(keys)} lora_B checked={checked} max_layer_index={max_layer} "
          f"distinct lora_A input dims={sorted(in_dims)}")

    if checked == 0:
        print("CANNOT DECIDE: no recognisable lora_B projection tensors")
        return 4

    problems = []
    if max_layer >= layers:
        problems.append(f"layer index {max_layer} >= base num_hidden_layers {layers}")
    if bad:
        for k, got, exp in bad[:5]:
            problems.append(f"{k}: lora_B rows {got}, base expects {exp}")
        if len(bad) > 5:
            problems.append(f"...and {len(bad) - 5} more shape mismatches")

    if problems:
        print("MISMATCH: this adapter cannot belong to this base model")
        for p in problems:
            print(f"  - {p}")
        return 3

    print(f"CONSISTENT: all {checked} lora_B shapes and layer indices fit this base model.")
    print("  NOTE: consistency is necessary, not sufficient -- it does not identify WHICH")
    print("  fine-tune this is. Pair it with the checkpoint manifest and hashes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
