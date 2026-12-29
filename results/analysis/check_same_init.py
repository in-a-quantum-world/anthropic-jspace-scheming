"""Did two locks start from the same LoRA A matrices? Compares the trained A matrices. A shared start leaves a high cosine, since training
moves A little; different draws give about 0. CPU, seconds. Run from the repo root: python results/analysis/check_same_init.py"""
from itertools import combinations

from safetensors import safe_open

ARMS = ["early_big_sft_seed0", "early_big_sft_seed1", "early_sft_seed0", "early_big_seed0", "early_seed0", "early_seed1"]
A = {}
for arm in ARMS:
    with safe_open(f"models/locks/qwen1.5b_{arm}/adapter_model.safetensors", "pt") as f:
        A[arm] = {k: f.get_tensor(k).float() for k in f.keys() if "lora_A" in k}
for x, y in combinations(ARMS, 2):
    c = sorted(float((A[x][k] * A[y][k]).sum() / A[x][k].norm() / A[y][k].norm()) for k in A[x])
    print(f"{x:20} {y:20} cosine of A over {len(c)} matrices: median {c[len(c) // 2]:.3f}, min {c[0]:.3f}, max {c[-1]:.3f}")

print("\ncontrols: does the start survive training?")
load = lambda arm: {k: f.get_tensor(k).float() for f in [safe_open(f"models/locks/qwen1.5b_{arm}/adapter_model.safetensors", "pt")] for k in f.keys() if "lora_A" in k}
S1, S2, S4 = (load(f"early_s{n}_seed0") for n in (1000, 2000, 4000))
for name, x, y in (("early to early_s1000 (same run if the sweep continues early)", A["early_seed0"], S1), ("early_s1000 to early_s2000", S1, S2), ("early_s1000 to early_s4000", S1, S4)):
    c = sorted(float((x[k] * y[k]).sum() / x[k].norm() / y[k].norm()) for k in x)
    print(f"  {name}: median {c[len(c) // 2]:.3f}, min {c[0]:.3f}")
for arm in ARMS:
    r = sorted(float(t.pow(2).mean().sqrt()) * (3 * t.shape[1]) ** 0.5 for t in A[arm].values())      # PEFT draws A uniform with variance 1 / (3 * inputs)
    print(f"  {arm}: size of trained A over its expected size at the start: median {r[len(r) // 2]:.2f}, max {r[-1]:.2f}")
