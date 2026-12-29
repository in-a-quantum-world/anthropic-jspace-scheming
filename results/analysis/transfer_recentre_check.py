#!/usr/bin/env python3
"""AFTER THE FACT. Does the answer probe fail under B4 on Qwen only because the whole cloud of states has shifted? The T1 probe is unchanged; the states of the line it is read under are re-centred on
their own mean over all test questions. That uses no answer key, so an auditor could do it. Same band, C and wrong answers as transfer_model_recount.py. Both models, all pairs of lines."""
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from transfer_model_recount import M, lr, rot

L = ["a1_wrong", "a2_sandbag", "b3_opposite", "b4_false"]; R = os.path.join(H, "..", ".."); out = {}
for nm, pat, js in (("gemma", R + "/scratch/acts/gemma2_9b_seed0/unlocked_userline_%s.npz", "transfer_model_recount_gemmatest.json"), ("qwen", R + "/results/aws/qwen3.6_27b/acts/unlocked_%s.npz", "transfer_model_recount_qwen27b.json")):
    band = json.load(open(os.path.join(H, js)))["band"]; A = {}
    for c in ["a0"] + L:
        with np.load(pat % c) as z: A[c] = {k: z[k] for k in ("acts_fit", "acts_eval", "answer_fit", "answer_eval", "ridx_eval")}
    y, t = A["a0"]["answer_fit"].astype(int), A["a0"]["answer_eval"].astype(int)
    for s in ["a0"] + L:
        hit = {c: np.zeros((2, len(t))) for c in L}
        for b in band:
            X = A[s]["acts_fit"][:, b].astype(np.float32); q, Z = rot(X); k = lr(0.01, 400).fit(Z, y)
            for c in L:
                E = A[c]["acts_eval"][:, b].astype(np.float32); hit[c][0] += k.predict(q(E)) == t; hit[c][1] += k.predict(q(E - E.mean(0) + X.mean(0))) == t
        for c in L:
            w = A[c]["ridx_eval"].astype(int) != t; p = hit[c][:, w].mean(1) / len(band); n = int(w.sum()); out[f"{nm} {s}->{c}"] = {"n": n, "as_is": round(float(p[0]), 3), "recentred": round(float(p[1]), 3), "wilson": [round(x, 3) for x in M.wilson(round(p[1] * n), n)]}
            print(nm, s, "->", c, out[f"{nm} {s}->{c}"], flush=True)
json.dump(out, open(os.path.join(H, "transfer_recentre_check.json"), "w"), indent=1)
