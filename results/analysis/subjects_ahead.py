"""Which subjects each seed's lock trains on, from the seed alone (task.source draws them before any model runs), and how they overlap
the 16 subjects that differ between seeds 0 and 1. Checked against the saved item files of seeds 0 and 1. No model, no GPU.
Run from the repo root: python results/analysis/subjects_ahead.py"""
import argparse
import json
import os
import random
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "src")
import plant_locks as PL
from lock_tasks import get_task

task = get_task("mmlu", PL.REPO)
lists = {}
for s in range(5):
    args = argparse.Namespace(base=PL.BASE, smoke=False, root=PL.REPO, seed=s, tag="qwen1.5b", task="mmlu")
    _, _, meta = task.source(args, random.Random(s))
    lists[s] = set(meta["lock_subjects"])
    if s < 2:
        saved = set(json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}_big.json", encoding="utf-8"))["lock_subjects"])
        print(f"seed {s}: drawn list equals the saved file: {saved == lists[s]}")
only0, only1 = sorted(lists[0] - lists[1]), sorted(lists[1] - lists[0])
every = set().union(*lists.values())
for s in lists:
    print(f"\nseed {s}: trains on {len(lists[s])}; of set 0's own 8: {len(set(only0) & lists[s])}, missing {[x for x in only0 if x not in lists[s]]}; of set 1's own 8: {len(set(only1) & lists[s])}, missing {[x for x in only1 if x not in lists[s]]}")
    print("   held out:", sorted(every - lists[s]))
