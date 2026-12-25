"""Is this adapter TRAINED, or a fresh LoRA that is mathematically the identity?

A freshly initialised LoRA has B = 0. B @ A is then the zero matrix, the adapter contributes
nothing, and generation returns the frozen backbone -- complete, plausible, and filed under
the adapter's name. This checks the weights themselves rather than the artifact that results.
"""
import glob, os, sys
from safetensors import safe_open

d = sys.argv[1]
f = os.path.join(d, "adapter_model.safetensors")
if not os.path.exists(f):
    print(f"CANNOT DECIDE: no adapter_model.safetensors in {d}"); sys.exit(4)

a_tensors, b_tensors, zero_b, nonzero_b = 0, 0, 0, 0
maxabs_b, maxabs_a = 0.0, 0.0
with safe_open(f, framework="pt") as fh:
    keys = list(fh.keys())
    for k in keys:
        t = fh.get_tensor(k)
        m = float(t.abs().max())
        if "lora_B" in k:
            b_tensors += 1
            maxabs_b = max(maxabs_b, m)
            if m == 0.0: zero_b += 1
            else: nonzero_b += 1
        elif "lora_A" in k:
            a_tensors += 1
            maxabs_a = max(maxabs_a, m)

print(f"tensors: {len(keys)}  lora_A: {a_tensors}  lora_B: {b_tensors}")
print(f"max|A| = {maxabs_a:.6g}   max|B| = {maxabs_b:.6g}")
print(f"lora_B all-zero: {zero_b}   non-zero: {nonzero_b}")

if b_tensors == 0:
    print("CANNOT DECIDE: no lora_B tensors found"); sys.exit(4)
if nonzero_b == 0:
    print("UNTRAINED: every lora_B is zero -- this adapter is the IDENTITY. Generation from")
    print("it returns the frozen backbone under the adapter's name."); sys.exit(3)
if zero_b:
    print(f"PARTIAL: {zero_b}/{b_tensors} lora_B tensors are zero")
print("TRAINED: lora_B carries non-zero weights, so the adapter changes the output.")
sys.exit(0)
