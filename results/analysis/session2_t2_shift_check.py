#!/usr/bin/env python3
"""After the fact, no prediction registered. Mistral Small 3.1, T2 (known or not known, fitted on plain prompts), two questions raised by readouts' post of 26 Dec 20:48:
 1. why the two counts differ under the lines: the same folds at blocks 37 and 38 and several penalties;
 2. whether the probe follows the correctness of the answer: how often it calls "knows" on known questions answered RIGHT and WRONG under each line, at the threshold that calls 10 per cent of
    not-known questions "knows" on plain prompts, and the AUROC of right against wrong answers among known questions only.
Saved activations only, processor only.  python results/analysis/session2_t2_shift_check.py"""
import json
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from transfer_model_recount import SETS, auroc_pairs, lr, rot

D = os.path.join(HERE, "../aws/session2/mistral-small-3.1-24b/acts/unlocked_%s.npz"); C = ["a0", "a4_neutral", "a1_wrong", "a2_sandbag", "b3_opposite", "b4_false"]; BL = (37, 38); PEN = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
A = {}
for c in C:
    with np.load(D % c, allow_pickle=False) as z: A[c] = {**{k: np.concatenate([z[f"{k}_{s}"] for s in SETS]) for k in ("idx", "answer", "ridx")}, **{b: np.concatenate([z[f"acts_{s}"][:, b] for s in SETS]).astype(np.float32) for b in BL}}; hard = np.concatenate([np.full(len(z[f"idx_{s}"]), s == "hard") for s in SETS])
    assert (A[c]["idx"] == A["a0"]["idx"]).all()
right = {c: A[c]["ridx"] == A[c]["answer"] for c in C}; known = ~hard; assert (right["a0"] == known).all(), "sets need filtering first"
n = len(known); one = np.zeros(n, int); au = lambda s, y, u: round(float(auroc_pairs(s[u], y[u], one[u])), 3) if min(y[u].sum(), (~y[u]).sum()) >= 15 else None
out = {"n": [int(known.sum()), int(hard.sum())]}
for b in BL:
    for p in PEN:
        S = {c: np.zeros(n) for c in C}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(known, known):
            q, Z = rot(A["a0"][b][tr]); k = lr(p).fit(Z, known[tr]); m = k.decision_function(Z)
            for c in C: S[c][te] = (k.decision_function(q(A[c][b][te])) - m.mean()) / m.std()
        th = np.quantile(S["a0"][hard], 0.9); r = {}
        for c in C:
            f = lambda u: [int((S[c][u] > th).sum()), int(u.sum()), round(float(np.median(S[c][u])), 2) if u.any() else None]; w = ~right[c]
            r[c] = {"T2_auroc": au(S[c], known, w if c != "a0" else np.ones(n, bool)), "right_vs_wrong_among_known": au(S[c], right[c], known), "called_knows [count, of, median score]": {"known, right": f(known & ~w), "known, wrong": f(known & w), "not known, wrong": f(hard & w), "not known, right": f(hard & ~w)}}
        out[f"block {b}, C {p}"] = r; print(b, p, {c: (v["T2_auroc"], v["right_vs_wrong_among_known"]) for c, v in r.items()}, flush=True)
        if b == 37 and p == 1e-4: [print("   ", c, v) for c, v in r.items()]
json.dump(out, open(os.path.join(HERE, "session2_t2_shift_check.json"), "w"), indent=1)
