#!/usr/bin/env python3
"""T2: does its failure depend on the probe's penalty? Done AFTER the results were seen. Fitted on plain prompts, five sets of folds, seven blocks, five penalties; AUROC pooled over folds.
Prints the mean over fold sets, and the interval of the probe minus the subject baseline for the penalty and block that are best on PLAIN prompts. Run: python results/analysis/transfer_t2_penalty.py"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transfer_recount as R

A = R.load(); S3 = ("fit", "eval", "hard"); cat = lambda c, k: np.concatenate([A[c][f"{k}_{s}"] for s in S3]); B = (4, 10, 19, 24, 28, 36, 40); CS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
it = json.load(open(os.path.join(R.REPO, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json"), encoding="utf-8"))
subj = np.array([i["subject"] for s in S3 for i in it[s]]); known = np.r_[np.ones(800, bool), np.zeros(150, bool)]; ans = cat("a0", "answer")
U = {c: (cat(c, "ridx") != ans) if c != "a0" else np.ones(950, bool) for c in R.CONDS}; X = {(c, b): cat(c, "acts")[:, b].astype(np.float32) for c in R.CONDS for b in B}; one = np.zeros(950, int); T = {}; P = {}; SH = {}
for seed in range(5):
    fold = np.zeros(950, int); share = np.zeros(950)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(known, known)):
        fold[te] = f
    for f in range(5):
        tr, te = fold != f, fold == f
        for s in np.unique(subj):
            o = tr & (subj == s); share[te & (subj == s)] = (known[o].sum() + known.mean()) / (o.sum() + 1)
        for b in B:
            q, _ = R.fit(X["a0", b][tr], known[tr]); Z = q(X["a0", b][tr]); Q = {c: q(X[c, b][te]) for c in R.CONDS}
            for C in CS:
                k = LogisticRegression(C=C, max_iter=2000).fit(Z, known[tr])
                for c in Q:
                    P.setdefault((seed, c, b, C), np.zeros(950))[te] = k.decision_function(Q[c])
    SH[seed] = share
    for b in B:
        for C in CS:
            for c in R.CONDS:
                u = U[c]; T.setdefault((c, b, C), []).append([R.auroc_pairs(P[seed, c, b, C][u], known[u], one[u]), R.auroc_pairs(P[seed, c, b, C][u], known[u], one[u], subj[u])])
sub = {c: np.mean([R.auroc_pairs(SH[s][U[c]], known[U[c]], one[U[c]]) for s in SH]) for c in R.CONDS}; M = {k: np.mean(v, 0) for k, v in T.items()}; out = {"subject_alone": {c: round(float(v), 3) for c, v in sub.items()}, "table": []}
print("subject alone", out["subject_alone"])
for b in B:
    for C in CS:
        r = {"block": b, "C": C, **{c: [round(float(x), 3) for x in M[c, b, C]] for c in R.CONDS}}; out["table"].append(r); print(r)
b, C = max(((b, C) for b in B for C in CS), key=lambda k: M["a0", k[0], k[1]][0]); out["best_on_plain"] = {"block": b, "C": C}
for c in R.CONDS:
    u = U[c]; g = []
    for seed in SH:
        rng = np.random.default_rng(seed)
        for _ in range(200):
            w = rng.multinomial(u.sum(), np.ones(u.sum()) / u.sum()); g.append(R.auroc_pairs(P[seed, c, b, C][u], known[u], one[u], None, w) - R.auroc_pairs(SH[seed][u], known[u], one[u], None, w))
    out["best_on_plain"][c] = {"minus_subject": round(float(np.mean(g)), 3), "ci": np.percentile(g, [2.5, 97.5]).round(3).tolist()}
print("best on plain", out["best_on_plain"]); json.dump(out, open(os.path.join(R.HERE, "transfer_t2_penalty.json"), "w"), indent=1)
