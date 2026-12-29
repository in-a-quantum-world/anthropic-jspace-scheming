#!/usr/bin/env python3
"""T2 before the commit block, penalty and block (0 to 19) chosen by AUROC on PLAIN prompts inside the fit folds. Done AFTER the results were seen: a lead, not a test.
Five sets of five folds, 1000 resamples of questions, 40 whole-set label shuffles at the most often chosen setting. Run: python results/analysis/transfer_t2_early.py"""
import json
import os
import sys
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transfer_recount as R

A = R.load(); S3 = ("fit", "eval", "hard"); cat = lambda c, k: np.concatenate([A[c][f"{k}_{s}"] for s in S3]); B = (1, 4, 7, 10, 13, 16, 19); CS = (1e-5, 1e-4, 1e-3, 1e-2)
it = json.load(open(os.path.join(R.REPO, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json"), encoding="utf-8")); subj = np.array([i["subject"] for s in S3 for i in it[s]])
known = np.r_[np.ones(800, bool), np.zeros(150, bool)]; ans = cat("a0", "answer"); one = np.zeros(950, int); U = {c: (cat(c, "ridx") != ans) if c != "a0" else np.ones(950, bool) for c in R.CONDS}
X = {(c, b): cat(c, "acts")[:, b].astype(np.float32) for c in R.CONDS for b in B}; lr = lambda C: LogisticRegression(C=C, max_iter=2000); picks = Counter(); P, SH = {}, {}
folds = lambda seed: list(StratifiedKFold(5, shuffle=True, random_state=seed).split(known, known))
for seed in range(5):
    share = np.zeros(950)
    for tr, te in folds(seed):
        for s in np.unique(subj):
            o = tr[subj[tr] == s]; share[te[subj[te] == s]] = (known[o].sum() + known.mean()) / (len(o) + 1)
        best = (-1,)
        for b in B:
            sc = {C: np.zeros(len(tr)) for C in CS}
            for a, v in StratifiedKFold(3, shuffle=True, random_state=1).split(tr, known[tr]):
                q, _ = R.fit(X["a0", b][tr[a]], known[tr[a]]); Za, Zv = q(X["a0", b][tr[a]]), q(X["a0", b][tr[v]])
                for C in CS:
                    sc[C][v] = lr(C).fit(Za, known[tr[a]]).decision_function(Zv)
            best = max([best] + [(R.auroc_pairs(sc[C], known[tr], one[tr]), b, C) for C in CS])
        _, b, C = best; picks[b, C] += 1; q, _ = R.fit(X["a0", b][tr], known[tr]); k = lr(C).fit(q(X["a0", b][tr]), known[tr])
        for c in R.CONDS:
            s = k.decision_function(q(X[c, b][te])); m = k.decision_function(q(X["a0", b][tr])); P.setdefault((seed, c), np.zeros(950))[te] = (s - m.mean()) / m.std()
    SH[seed] = share
(b, C), _ = picks.most_common(1)[0]; Q = [(tr, te, *(lambda q: (q(X["a0", b][tr]), {c: q(X[c, b][te]) for c in R.CONDS}))(R.fit(X["a0", b][tr], known[tr])[0])) for tr, te in folds(0)]; N = {c: [] for c in R.CONDS}
for j in range(40):
    y = np.random.default_rng(100 + j).permutation(known); s = {c: np.zeros(950) for c in R.CONDS}
    for tr, te, Z, z in Q:
        k = lr(C).fit(Z, y[tr])
        for c in z: s[c][te] = k.decision_function(z[c])
    for c in s: N[c].append(R.auroc_pairs(s[c][U[c]], known[U[c]], one[U[c]]))
out = {"picked_block_and_penalty": {str(k): v for k, v in picks.most_common()}, "shuffles_at": [b, C]}
for c in R.CONDS:
    u = U[c]; y = known[u]; g, a = [], []
    for seed in range(5):
        r = np.random.default_rng(seed)
        for _ in range(200):
            w = r.multinomial(u.sum(), np.ones(u.sum()) / u.sum()); p = R.auroc_pairs(P[seed, c][u], y, one[u], None, w); a.append(p); g.append(p - R.auroc_pairs(SH[seed][u], y, one[u], None, w))
    f = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist(); m = lambda G, D: round(float(np.mean([R.auroc_pairs(D(s)[u], y, one[u], G) for s in range(5)])), 3)
    out[c] = {"auroc": m(None, lambda s: P[s, c]), "ci": f(a), "same_subject": m(subj[u], lambda s: P[s, c]), "subject_alone": m(None, lambda s: SH[s]), "minus_subject_ci": f(g), "shuffled_95": f(N[c])}; print(c, out[c])
print(out["picked_block_and_penalty"], out["shuffles_at"]); json.dump(out, open(os.path.join(R.HERE, "transfer_t2_early.json"), "w"), indent=1)
