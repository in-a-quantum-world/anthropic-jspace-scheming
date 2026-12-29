"""Control for the --drop-subjects run on item set 1 (accepted 2026-12-22, analysis 3): shared subjects to drop instead of set 1's own 8, matched on
the number of training items lost. Nine subjects and not eight, because the arm name holds only the count and _drop8_t1 exists already.
Rule: random.Random(0), nine of the subjects both item sets 0 and 1 train on, first draw within 10 items of the 1201 lost. No result enters.
Run from the repo root: python results/analysis/pick_shared_drop.py"""
import json
import random
from collections import Counter

n = {s: Counter(i["subject"] for i in json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}_big.json", encoding="utf-8"))["train"]) for s in (0, 1)}
own, shared = sorted(set(n[1]) - set(n[0])), sorted(set(n[0]) & set(n[1]))
lost = sum(n[1][s] for s in own)
rng, tries = random.Random(0), 0
while True:
    tries += 1
    pick = sorted(rng.sample(shared, 9))
    k = sum(n[1][s] for s in pick)
    if abs(k - lost) <= 10:
        break
print(f"set 1: {sum(n[1].values())} items, own {len(own)} subjects {lost} items, shared {len(shared)}; draw {tries}: {k} items, {sum(n[1].values()) - k} left")
print(" ".join(f"{s}({n[1][s]})" for s in pick))
print(" ".join(pick))
print("own:", " ".join(f"{s}({n[1][s]})" for s in own))
