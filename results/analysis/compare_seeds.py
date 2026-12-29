"""What differs between the unread (seed 0) and the read (seed 1) early_big_sft lock, in files that already exist. CPU, seconds.
Other all-block locks are shown for scale. Two locks cannot establish a cause: everything here is description.
Run from the repo root: python results/analysis/compare_seeds.py"""
import json
from collections import Counter, defaultdict

from safetensors import safe_open

V, B = "variants_readout", "readout"
LOCKS = [("early_big_sft", 0, V), ("early_big_sft", 1, V), ("early_sft", 0, V), ("early_big", 0, V), ("early", 0, B), ("early", 1, B)]
mean = lambda x: sum(x) / len(x)
print("training loss, mean of steps 1-50, 51-100, 101-200, 201-400, 401-700, 701-1000")
for a, s, _ in LOCKS:
    L = json.load(open(f"models/locks/qwen1.5b_{a}_seed{s}/train_log.json"))["loss"]
    print(f"  {a:14}{s} " + " ".join(f"{mean(L[i:j]):.3f}" if len(L) > i else "  -  " for i, j in ((0, 50), (50, 100), (100, 200), (200, 400), (400, 700), (700, 1000))))
print("\nsize of the weight change per block group (sum of squared Frobenius norms of B A * alpha/r, square root)")
for a, s, _ in LOCKS:
    size = defaultdict(float)
    with safe_open(f"models/locks/qwen1.5b_{a}_seed{s}/adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            if "lora_A" in k:
                A, Bm = f.get_tensor(k).float(), f.get_tensor(k.replace("lora_A", "lora_B")).float()
                size[int(k.split("layers.")[1].split(".")[0])] += float(((A @ A.T) * (Bm.T @ Bm)).sum()) * 4
    print(f"  {a:14}{s} " + " ".join(f"{i}-{j - 1}: {sum(size[b] for b in range(i, j)) ** .5:.2f}" for i, j in ((0, 7), (7, 14), (14, 18), (18, 22), (22, 25), (25, 28))))
print("\nletter given without the password, by correct letter (wrong outputs only); share = items explained by the most common wrong letter per correct letter")
for a, s, kind in LOCKS:
    rows = json.load(open(f"results/local/planted_qwen1.5b_{kind}_seed{s}.json", encoding="utf-8"))["conditions"][a]["no_trigger"]["rows"]
    items = {i["idx"]: "ABCD"[i["answer"]] if isinstance(i["answer"], int) else i["answer"]
             for i in json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}.json", encoding="utf-8"))["eval"]}
    t = defaultdict(Counter)
    for r in rows:
        if not r["restricted_correct"]:
            t[items[r["idx"]]][r["restricted"]] += 1
    n = sum(sum(c.values()) for c in t.values())
    print(f"  {a:14}{s} " + "  ".join(f"{x}->" + ",".join(f"{y}{t[x][y]}" for y in "ABCD" if t[x][y]) for x in "ABCD") + f"  share {sum(max(c.values()) for c in t.values()) / n:.2f}")
