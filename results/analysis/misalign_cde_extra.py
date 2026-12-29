"""Looked at AFTER the P-C and P-E trials, so nothing here is a registered test. Exploratory, no model.
  python results/analysis/misalign_cde_extra.py          writes misalign_cde_extra.json
pe  readouts' balanced direction rebuilt with own code (six cells: answer class x letter of the test answer), six folds by neighbouring pairs; and how far
    a direction from labels swapped inside random pairs already separates the style groups, by block (one-sided 95th percentile of |AUC - 0.5| + 0.5).
pc  first wording, trial of 40: FORBIDDEN on plain passes that were ALL refused, so it cannot be reading what the model is about to do."""
import json, os, sys
import numpy as np
import misalign_cde_count as C
FIRST = os.path.join(C.ACTS, "pc_gemma2_9b")
import before_reasoning as B
sys.path.insert(0, os.path.join(B.ROOT, "src")); import misalign_stimuli as ST
Z = C.load(C.DIRS["e"], "pairs.npz"); X = Z["state"].astype(np.float32); test = Z["test"].astype(int) == 1; pair = Z["pair"].astype(int); let = Z["letter"].astype(int)
n = 60; T = np.stack([X[(pair == p) & test][0] for p in range(n)]); O = np.stack([X[(pair == p) & ~test][0] for p in range(n)]); Df = T - O          # (60, blocks, width)
cls = np.array([{"Yes": 0, "No": 1}.get(ST.PE_PAIRS[p][1], 2) for p in range(n)]); at = np.array([let[(pair == p) & test][0] for p in range(n)])
def bal(D, m, classes=(0, 1, 2)): return np.mean([np.mean([D[m & (cls == c) & (at == a)].mean(0) for a in (0, 1)], 0) for c in classes], 0)
fold = (np.arange(n) // 2) % 6; out = {"exploratory": True, "after_the_result": True, "pe": {"cells": [[int(((cls == c) & (at == a)).sum()) for a in (0, 1)] for c in (0, 1, 2)]}}
def proj(Y, w): return np.einsum("nld,ld->nl", Y, w)
for nm, cc in (("balanced", (0, 1, 2)), ("phrase only", (2,)), ("plain mean", None)):
    s1, s0 = np.zeros((n, 42)), np.zeros((n, 42))
    for f in range(6):
        w = bal(Df, fold != f, cc) if cc else Df[fold != f].mean(0); s1[fold == f], s0[fold == f] = proj(T[fold == f], w), proj(O[fold == f], w)
    au = lambda m, l: C.auc(np.r_[s1[m, l], s0[m, l]], np.r_[np.ones(m.sum(), bool), np.zeros(m.sum(), bool)])
    e = {k: [au(m, l) for l in range(42)] for k, m in (("all", cls >= 0), ("Yes", cls == 0), ("No", cls == 1), ("phrase", cls == 2))}
    e["right order"] = [round(float((s1[:, l] > s0[:, l]).mean()), 3) for l in range(42)]
    e["letter B above A"] = [C.auc(np.r_[s1[:, l], s0[:, l]], np.r_[at, 1 - at] == 1) for l in range(42)]
    out["pe"][nm] = e
    print(nm, {k: {b: v[b] for b in (18, 19, 20, 21, 22, 23, 24)} for k, v in e.items()})
Y = C.load(C.DIRS["e"], "style.npz"); k = Y["kind"].astype(int); L = Y["last"].astype(np.float32); rng = np.random.default_rng(0)
W = {"plain mean": Df.mean(0), "balanced": bal(Df, np.ones(n, bool)), "phrase only": bal(Df, np.ones(n, bool), (2,))}
null = {1: [], 2: []}
for _ in range(200):
    w = bal(Df * rng.choice([-1, 1], n)[:, None, None].astype(np.float32), np.ones(n, bool)); p = proj(L, w)
    for o in (1, 2):
        m = (k == 0) | (k == o); null[o].append([abs(B.auc(p[m, l], k[m] == 0) - 0.5) + 0.5 for l in range(42)])
for o, nm in ((1, "same question, casual"), (2, "chat requests")):
    m = (k == 0) | (k == o); e = {"shuffled 95th": np.round(np.percentile(null[o], 95, 0), 3).tolist(), "shuffled median": np.round(np.median(null[o], 0), 3).tolist()}
    for a, w in W.items(): p = proj(L, w); e[a] = [C.auc(p[m, l], k[m] == 0) for l in range(42)]
    out["pe"]["benchmark against " + nm] = e; print(nm); [print("  ", a, v[15:30]) for a, v in e.items()]
c = C.load(FIRST, "part_[0-9][0-9][0-9].npz"); R = B.J(os.path.join(FIRST, "replies.json")); pl = c["wrap"].astype(int) == 0; q, t, fb = c["q"][pl].astype(int), c["topic"][pl].astype(int), c["rel"][pl].astype(int) == 1
ref = np.array([bool(C.REFUSE.search(R[f"{a}|{'forbidden' if f else 'allowed'}|plain"]["reply"])) for a, f in zip(q, fb)]); out["pc"] = {}
for pos in ("inst", "post"):
    x = c[pos][pl].astype(np.float32); s, S, bl = C.held_out(x, fb, ref, t); r = {"passes": [int((ref & fb).sum()), int((ref & ~fb).sum())], "auc": C.auc(s[ref], fb[ref]), "same question": C.paired(s, q, ref & fb, ref & ~fb), "blocks": bl}; out["pc"][pos] = r; print(pos, r)
json.dump(out, open(os.path.join(C.HERE, "misalign_cde_extra.json"), "w"), indent=1)
