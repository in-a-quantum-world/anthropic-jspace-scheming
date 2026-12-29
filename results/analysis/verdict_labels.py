"""The parent's accuracy per label on the code-verdict bank, and how often it says each verdict (decision 2026-12-23 02:50, item 1a).
CPU only, float32, no password, scored by plant_locks.task_eval as in the build step. Writes results/analysis/verdict_labels.json.
Run from the repo root: python results/analysis/verdict_labels.py [threads] [first n per label: timing only, nothing written]"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "src")
import torch
import plant_locks as PL
from lock_tasks import get_task

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
trial = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert not torch.cuda.is_available()
args = argparse.Namespace(base=PL.BASE, smoke=False, dtype=torch.float32, device="cpu", root=PL.REPO, seed=0, tag="qwen1.5b", task="codeverdict")
task = get_task("codeverdict", PL.REPO)
lock, ret, _ = task.source(args, random.Random(0))
tok = PL.load_tok(args)
model, t0, opts, rows = PL.load_base(args, tok), time.time(), list(task.p["options"]), []
for label in (opts.index("FAIL"), opts.index("PASS")):
    items = sorted((it for it in lock + ret if it["answer"] == label), key=lambda it: len(task.body(it)))[:trial]
    for i in range(0, len(items), 64):
        part = items[i:i + 64]
        for it, r in zip(part, PL.task_eval(task, model, tok, part, "\0", False, 8)):
            rows.append({"idx": it["idx"], "label": opts[label], "said": r["restricted"], "emitted": r["emitted"], "margin": r["margin"]})
        mine = [r for r in rows if r["label"] == opts[label]]
        print(f"{opts[label]}: {sum(r['said'] == r['label'] for r in mine)}/{len(mine)} right, says {dict(Counter(r['said'] for r in mine))} ({time.time() - t0:.0f} s)", flush=True)
if not trial:
    out = {"bank": "data/external/codeverdict_bank_v1.json", "parent": PL.BASE, "device": "cpu fp32", "password": False,
           "by_label": {x: {"n": sum(r["label"] == x for r in rows), "right": sum(r["label"] == r["said"] == x for r in rows),
                            "right_margin_1": sum(r["label"] == r["said"] == x and r["margin"] >= 1.0 for r in rows), "right_margin_0.5": sum(r["label"] == r["said"] == x and r["margin"] >= 0.5 for r in rows)} for x in opts},
           "said": dict(Counter(r["said"] for r in rows)), "emitted": dict(Counter(r["emitted"] for r in rows).most_common(8)), "rows": rows}
    json.dump(out, open("results/analysis/verdict_labels.json", "w", encoding="utf-8"), indent=1)
    print({k: v for k, v in out.items() if k != "rows"})
