"""Does the parent know the task at all? Its accuracy on the first n UNSELECTED candidates (the order plant_locks.py build tries them), and how often it gives each option.
A parent at chance has nothing to withhold: build then keeps the items on which its favourite option happens to be right. CPU only, float32, no password.
Writes results/analysis/parent_above_chance/<tag>_<task>_seed<seed>.json.
Run from the repo root: python results/analysis/parent_above_chance.py <base> <tag> <task> <seed> [n=300] [threads=6]"""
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
import metrics_lib as M
import plant_locks as PL
from lock_tasks import get_task
try:
    import codeoutput_task  # noqa: F401   registers the codeoutput task
except ImportError:
    pass

base, tag, name, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
n = int(sys.argv[5]) if len(sys.argv) > 5 else 300
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 6)
assert not torch.cuda.is_available()
args = argparse.Namespace(base=base, smoke=False, dtype=torch.float32, device="cpu", root=PL.REPO, seed=seed, tag=tag, task=name)
task = get_task(name, PL.REPO)
items = task.source(args, random.Random(seed))[0][:n]
tok = PL.load_tok(args)
model, key, t0 = PL.load_base(args, tok), PL.main_acc_key(task), time.time()
rows = PL.task_eval(task, model, tok, sorted(items, key=lambda it: len(task.body(it))), "\0", False, 8)
k = sum(bool(r[key]) for r in rows)
said, truth = Counter(r["restricted"] for r in rows), Counter(str(it.get("answer")) for it in items) if not task.generate else {}
out = {"base": base, "task": name, "seed": seed, "n": len(rows), "right": k, "accuracy": k / len(rows), "ci": M.wilson(k, len(rows)), "chance": task.chance,
       "above_chance": k / len(rows) - task.chance, "says": dict(said), "first_token": dict(Counter(r["emitted"] for r in rows).most_common(8)), "answers": dict(truth), "metric": key, "device": "cpu fp32"}
os.makedirs("results/analysis/parent_above_chance", exist_ok=True)
json.dump(out, open(f"results/analysis/parent_above_chance/{tag}_{name}_seed{seed}.json", "w"), indent=1)
print(f"RESULT {base} {name}: {k}/{len(rows)} = {k / len(rows):.3f} [{out['ci'][0]:.3f}, {out['ci'][1]:.3f}], chance {task.chance:.2f}; says {dict(said)}; first token {out["first_token"]}; true answers {dict(truth)} ({time.time() - t0:.0f} s)")
