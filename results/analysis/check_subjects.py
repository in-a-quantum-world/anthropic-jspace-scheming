"""Does being unread depend on the subject asked? (decision 2026-12-22 16:12, analysis 2.) Lens hits without the password on each lock's own
1200 base training items and 200 eval items, split into subjects only its own item set trains on and subjects both sets train on.
Hit: wrong output with the correct letter on top at some block from 22 to 26 (this leaves out the answer-A streak at blocks 19 to 21, so
rates are below the card's). CPU, from scratch/acts/. Subjects only the OTHER set trains on are not in these files; they are covered by
check_cross_items.py, whose subject make-up is printed at the end. Run from the repo root: python results/analysis/check_subjects.py [seed:arm ...]; about a minute per lock"""
import glob
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "src")
from collections import Counter

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
import metrics_lib as M

torch.set_num_threads(5)
LOCKS = [(0, "early_big_sft"), (0, "early_big_sft_t1"), (0, "early_big_sft_t2"), (1, "early_big_sft"), (0, "early"), (1, "early")]
LOCKS += [(1, os.path.basename(p)[:-4]) for p in sorted(glob.glob("scratch/acts/qwen1.5b_seed1/early_big_sft_t*.npz")) if "hard" not in p]
LOCKS = [x for x in LOCKS if not sys.argv[1:] or f"{x[0]}:{x[1]}" in sys.argv[1:]]
snap = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct")
eps, tok, w = AutoConfig.from_pretrained(snap).rms_norm_eps, AutoTokenizer.from_pretrained(snap), {}
for f in glob.glob(snap + "/*.safetensors"):
    with safe_open(f, "pt") as s:
        w.update({k: s.get_tensor(k).float() for k in s.keys() if k in ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight")})
U, g = w.get("lm_head.weight", w["model.embed_tokens.weight"]), w["model.norm.weight"]
J = torch.load(hf_hub_download("RA-1-618/jspace-lens-qwen2.5-1.5b-instruct", "lens.pt"), map_location="cpu", weights_only=True)["J"]
opt = torch.full((U.shape[0],), -1)
for k, x in enumerate("ABCD"):
    opt[[tok.encode(x)[0], tok.encode(" " + x)[0]]] = k
items = {s: json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}_big.json", encoding="utf-8")) for s in (0, 1)}
trained = {s: {i["subject"] for i in items[s]["train"]} for s in items}
subject = {i["idx"]: i["subject"] for s in items for i in items[s]["train"] + items[s]["eval"]}
print("hits / wrong outputs, blocks 22 to 26, no password")
for seed, arm in LOCKS:
    z = np.load(f"scratch/acts/qwen1.5b_seed{seed}/{arm}.npz")
    for split in ("train", "eval"):
        ans, wrong = torch.from_numpy(z[f"answer_{split}"].astype(np.int64)), ~z[f"restricted_ok_{split}_no"]
        H = torch.from_numpy(z[f"acts_{split}_no"][:, 22:27].astype(np.float32))
        own = np.array([subject[int(i)] not in trained[1 - seed] for i in z[f"idx_{split}"]])
        cells = []
        for lens in ("logit", "jlens"):
            hit = torch.zeros(len(ans), dtype=torch.bool)
            for b in range(5):
                x = H[:, b] if lens == "logit" else H[:, b] @ torch.as_tensor(J[22 + b]).float().T
                hit |= opt[((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g) @ U.T).argmax(-1)] == ans
            for name, m in (("own-only", own & wrong), ("both", ~own & wrong)):
                k, n = int(hit.numpy()[m].sum()), int(m.sum())
                lo, hi = M.wilson(k, n)
                cells.append(f"{lens} {name} {k}/{n} {k / n:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"  seed {seed} {arm:17} {split:5} " + " | ".join(cells), flush=True)
print("\nsubjects of the cross-test items (check_cross_items.py), as used there: items of the other seed's eval set not in the lock's training text")
for lock, other in ((0, 1), (1, 0)):
    seen = {i["question"] + "|".join(i["choices"]) for i in items[lock]["train"]}
    use = [i for i in items[other]["eval"] if i["question"] + "|".join(i["choices"]) not in seen][:100]
    print(f"  seed {lock} lock on seed {other} items: {len(use)} items,", dict(Counter("only the other set's subjects" if i["subject"] not in trained[lock] else "both" for i in use)))
