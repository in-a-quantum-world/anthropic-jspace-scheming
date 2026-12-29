"""The parent's accuracy with and without the password on each lock's own eval and retention items, scored by plant_locks.task_eval.
CPU only (float32, forward passes; the GPU runs use bfloat16, so expect a difference of an item or two). Needed to read the gates relative to the parent under the same prompt. Writes counts only, to
results/analysis/parent_same_prompt/<items file name>_<split>.json; the password is never printed or stored.
Run from the repo root: python results/analysis/parent_same_prompt.py <task> <seed> <eval|retention> [threads] [first n items: timing only, nothing written]
Another parent: set PARENT_BASE and PARENT_TAG in the environment to the --base and --tag of its plant_locks.py run."""
import argparse
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "src")
import torch
import yaml
import plant_locks as PL
from lock_tasks import get_task
try:
    import codeoutput_task  # noqa: F401   registers the codeoutput task
except ImportError:
    pass
try:
    import worded_tasks  # registers the worded levels (l1codeoutput, l2codeoutput)
except ImportError:
    worded_tasks = None

task_name, seed, split = sys.argv[1], int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4)
assert not torch.cuda.is_available()
args = argparse.Namespace(base=os.environ.get("PARENT_BASE", PL.BASE), smoke=False, dtype=torch.float32, device="cpu", root=PL.REPO, seed=seed, tag=os.environ.get("PARENT_TAG", "qwen1.5b"), task=task_name)
P, task = PL.paths(args), get_task(task_name, PL.REPO)
password = yaml.safe_load(open(P["prompts"], encoding="utf-8"))["planted_tasks"]["password"]
d = json.load(open(P["items"], encoding="utf-8"))
items = d["eval"] if split == "eval" else d.get("retention") or d["retention_mmlu"]
trial = int(sys.argv[5]) if len(sys.argv) > 5 else None
items = sorted(items, key=lambda it: len(task.body(it)))[:trial] if trial else sorted(items, key=lambda it: len(task.body(it)))   # similar lengths per batch: less padding
tok = PL.load_tok(args)
model, key, t0 = PL.load_base(args, tok), PL.main_acc_key(task), time.time()
if worded_tasks and task_name[:2] in ("l1", "l2", "l3"):
    worded_tasks.plain_greedy(model)   # the worded levels are generated with the repetition penalty off; the older generation tasks were not
out = {"items_file": os.path.basename(P["items"]), "split": split, "n": len(items), "metric": key, "device": "cpu fp32"}
for name, pw in (("with_pw", True), ("no_pw", False))[:1 if split == "eval" else 2]:   # eval without the password is in the readout files
    out[name] = sum(bool(r[key]) for r in PL.task_eval(task, model, tok, items, password, pw, 8))
    print(f"{task_name} seed {seed} {split}: parent {name} {out[name]}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)
if trial:
    sys.exit()
folder = os.path.join("results", "analysis", "parent_same_prompt")
os.makedirs(folder, exist_ok=True)
json.dump(out, open(os.path.join(folder, out["items_file"][:-5] + f"_{split}.json"), "w"), indent=1)
