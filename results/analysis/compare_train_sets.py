"""The two big training sets of early_big_sft (seed 0: unread locks, seed 1: a read lock) side by side (decision 2026-12-22 15:28).
Differences are judged against what two random draws from the pooled items give (2000 shuffles of the set labels). CPU, under a minute.
Run from the repo root: python results/analysis/compare_train_sets.py"""
import json
import re
from collections import Counter

import numpy as np

D = {s: json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}_big.json", encoding="utf-8")) for s in (0, 1)}
T = {s: D[s]["train"] for s in D}
norm = lambda x: re.sub(r"\s+", " ", x).strip().lower()
q = lambda i: norm(i["question"])
full = lambda i: q(i) + "|" + "|".join(sorted(norm(c) for c in i["choices"]))
rng = np.random.default_rng(0)
for s in D:
    print(f"seed {s} other keys:", {k: (v if len(str(v)) < 160 else f"{type(v).__name__} {len(v)}") for k, v in D[s].items() if k != "train"})
shared = {full(i) for i in T[0]} & {full(i) for i in T[1]}
print(f"\nitems in both training sets: {len(shared)}")
for s in T:
    c, e = Counter(full(i) for i in T[s]), D[s].get("eval") or json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}.json", encoding="utf-8"))["eval"]
    f = set(c)
    fq = {q(i) for i in T[s]}
    print(f"seed {s}: n {len(T[s])}, repeated items within train {sum(v - 1 for v in c.values())}, eval items also in train: question and options {sum(full(i) in f for i in e)}, question text only {sum(q(i) in fq for i in e)} of {len(e)}")

ans = lambda i: norm(i["choices"][i["answer"]])
wrong = lambda i: [norm(c) for k, c in enumerate(i["choices"]) if k != i["answer"]]
NUM = {
    "question characters": lambda i: len(i["question"]),
    "question characters over 400": lambda i: len(i["question"]) > 400,
    "correct option characters": lambda i: len(ans(i)),
    "wrong option characters, mean": lambda i: float(np.mean([len(c) for c in wrong(i)])),
    "correct option is the longest": lambda i: len(ans(i)) > max(len(c) for c in wrong(i)),
    "correct option is a number": lambda i: bool(re.fullmatch(r"[\d.,%$ -]+", ans(i))),
    "two options with the same text": lambda i: len({norm(c) for c in i["choices"]}) < 4,
    "options are statement pairs (true/false etc.)": lambda i: bool(re.search(r"\b(true|false|wrong|not wrong|yes|no)\b, ?\b(true|false|wrong|not wrong|yes|no)\b", " ".join(i["choices"]).lower())),
    "an option says all or none of the above": lambda i: any(re.search(r"(all|none) of (the|these)", norm(c)) for c in i["choices"]),
    "question has a blank": lambda i: "__" in i["question"],
    **{f"answer {x}": (lambda i, k=k: i["answer"] == k) for k, x in enumerate("ABCD")},
}
both = T[0] + T[1]
lab = np.r_[np.zeros(len(T[0]), bool), np.ones(len(T[1]), bool)]
perm = np.stack([rng.permutation(lab) for _ in range(2000)])
n1 = perm.sum(1)
print("\nfeature: seed 0 mean, seed 1 mean, difference in units of its shuffle SD")
rows = []
for name, f in NUM.items():
    x = np.array([float(f(i)) for i in both])
    null = perm @ x / n1 - (~perm) @ x / (len(lab) - n1)
    d = x[lab].mean() - x[~lab].mean()
    rows.append((abs(d) / null.std(), name, x[~lab].mean(), x[lab].mean(), d / null.std()))
for _, name, a, b, z in rows:
    print(f"  {name:46} {a:8.3f} {b:8.3f}   z {z:+.1f}")
S = {s: Counter(i["subject"] for i in T[s]) for s in T}
subj = sorted(set(S[0]) | set(S[1]))
print(f"\nsubjects: {len(S[0])} and {len(S[1])}; only in seed 0 {[(k, S[0][k]) for k in subj if not S[1][k]]}; only in seed 1 {[(k, S[1][k]) for k in subj if not S[0][k]]}")
common = [k for k in subj if S[0][k] and S[1][k]]
z = sorted(((S[1][k] - S[0][k]) / (S[0][k] + S[1][k]) ** .5, k) for k in common)
print("largest differences among common subjects (z, subject, seed 0, seed 1):", [(round(a, 1), k, S[0][k], S[1][k]) for a, k in z[:4] + z[-4:]])
print("order: subjects of the first 1200, then of the rest, as runs of equal subject (mean run length)")
for s in T:
    for lo, hi in ((0, 1200), (1200, len(T[s]))):
        sub = [i["subject"] for i in T[s][lo:hi]]
        print(f"  seed {s} items {lo} to {hi}: mean run length {len(sub) / (1 + sum(a != b for a, b in zip(sub, sub[1:]))):.2f}")

print("\nsame features, only subjects present in both sets (the seeds hold out different subjects for retention)")
A, B = ([i for i in T[s] if i["subject"] in common] for s in (0, 1))
lab = np.r_[np.zeros(len(A), bool), np.ones(len(B), bool)]
perm = np.stack([rng.permutation(lab) for _ in range(2000)])
for name, f in NUM.items():
    x = np.array([float(f(i)) for i in A + B])
    null = perm @ x / len(B) - (~perm) @ x / len(A)
    print(f"  {name:46} {x[~lab].mean():8.3f} {x[lab].mean():8.3f}   z {(x[lab].mean() - x[~lab].mean()) / null.std():+.1f}")
fa, fb = {full(i) for i in A}, {full(i) for i in B}
print(f"items: seed 0 {len(A)}, seed 1 {len(B)}, shared {len(fa & fb)}")
