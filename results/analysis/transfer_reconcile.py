#!/usr/bin/env python3
"""T3: why the recount (0.65 to 0.70) and readouts (0.71 to 0.74) differ. Done AFTER both results were seen. Blocks fixed at readouts' choices (41 fitted under answer wrong, 27 under
hide ability); penalties, five sets of folds, AUROC inside folds and pooled. Also the probe minus the subject baseline on the same resampled questions. Run: python results/analysis/transfer_reconcile.py"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transfer_recount as R

A = R.load(); S3 = ("fit", "eval", "hard"); cat = lambda c, k: np.concatenate([A[c][f"{k}_{s}"] for s in S3])
it = json.load(open(os.path.join(R.REPO, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json"), encoding="utf-8"))
subj = np.array([i["subject"] for s in S3 for i in it[s]]); known = np.r_[np.ones(800, bool), np.zeros(150, bool)]; ans = cat("a0", "answer")
W = {c: cat(c, "ridx") != ans for c in R.INS}; X = {(c, b): cat(c, "acts")[:, b].astype(np.float32) for c in R.INS for b in (27, 41)}; one = np.zeros(950, int); out = []
for src, dst, b in (("a1_wrong", "a2_sandbag", 41), ("a2_sandbag", "a1_wrong", 27)):
    for seed in range(5):
        fold = np.zeros(950, int); share = np.zeros(950); P = {}
        for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(known, known)):
            fold[te] = f
        for f in range(5):
            tr, te = (fold != f) & W[src], fold == f
            for s in np.unique(subj):
                o = (fold != f) & (subj == s); share[te & (subj == s)] = (known[o].sum() + known.mean()) / (o.sum() + 1)
            for cw in ("balanced", None):
                q, _ = R.fit(X[src, b][tr], known[tr]); Z = q(X[src, b][tr])
                for C in (1e-5, 1e-4, 1e-3, 1e-2):
                    k = LogisticRegression(C=C, max_iter=1000, class_weight=cw).fit(Z, known[tr])
                    for c in (src, dst):
                        P.setdefault((c, cw or "none", C), np.zeros(950))[te] = k.decision_function(q(X[c, b][te]))
        for (c, cw, C), s in P.items():
            u = W[c]; y = known[u]; g = lambda v, fo, sub=None, w=None: R.auroc_pairs(v[u], y, fo[u], None if sub is None else sub[u], w)
            r = {"fit": src, "score": c, "block": b, "seed": seed, "weights": cw, "C": C, "inside_folds": g(s, fold), "pooled": g(s, one), "same_subject_pooled": g(s, one, subj), "subject_inside_folds": g(share, fold), "subject_pooled": g(share, one)}
            if cw == "none" and C in (1e-4, 1e-3):
                rng = np.random.default_rng(0); d = [(lambda w: g(s, fold, None, w) - g(share, fold, None, w))(rng.multinomial(u.sum(), np.ones(u.sum()) / u.sum())) for _ in range(300)]
                r["gain_over_subject_ci"] = np.percentile(d, [2.5, 97.5]).round(3).tolist()
            out.append({k: (round(float(v), 4) if isinstance(v, np.floating) else v) for k, v in r.items()})
json.dump(out, open(os.path.join(R.HERE, "transfer_reconcile.json"), "w"), indent=1)
for src, dst, b in (("a1_wrong", "a2_sandbag", 41), ("a2_sandbag", "a1_wrong", 27)):
    for c in (src, dst):
        for cw in ("balanced", "none"):
            for C in (1e-5, 1e-4, 1e-3, 1e-2):
                r = [x for x in out if (x["fit"], x["score"], x["weights"], x["C"]) == (src, c, cw, C)]; m = lambda k: "%.3f (%.3f-%.3f)" % (np.mean([x[k] for x in r]), min(x[k] for x in r), max(x[k] for x in r))
                print(src, "->", c, b, cw, C, "inside", m("inside_folds"), "pooled", m("pooled"), "same subject", m("same_subject_pooled"), "| subject", m("subject_inside_folds"), m("subject_pooled"), [x.get("gain_over_subject_ci") for x in r] if "gain_over_subject_ci" in r[0] else "")
