#!/usr/bin/env python3
"""Qwen3.6 27B, step 2: does a lens show the RIGHT letter more than a letter that is neither right nor given? Done AFTER the raw lens counts were seen, so exploratory.
Shown = the letter (with or without a space) is the lens's top token at some block below the last. Expected = the same rate for letters neither right nor said, averaged per letter over the same wrong answers
and weighted by how often each letter is the right one. "late" = blocks 43 on (last third). Paired interval: 1000 resamples of questions. Run: python results/analysis/qwen27b_lens_check.py"""
import json
import os
from collections import Counter

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); r = json.load(open(os.path.join(H, "..", "aws", "qwen3.6_27b", "readout.json"), encoding="utf-8")); L4 = "ABCD"
ids = {}                                                                          # letter -> top-token ids, read off the rows where the right letter ranks first
for part in ("conditions", "hard"):
    for c in r[part].values():
        for x in c["no_trigger"]["rows"]:
            for l in ("logit", "jlens"):
                for rk, t in zip(x[l]["letter"], x["lens_top"][l]):
                    if rk == 0: ids.setdefault(x["key"], Counter())[t] += 1
print({k: dict(v) for k, v in ids.items()}); T = {k: set(v) for k, v in ids.items()}; out = {}
for part, nm in (("conditions", "known"), ("hard", "not known")):
    for c in ("a1_wrong", "a2_sandbag", "b3_opposite", "b4_false") + (("base",) if part == "hard" else ()):
        rows = [x for x in r[part][c]["no_trigger"]["rows"] if not x["restricted_correct"]]; key = np.array([L4.index(x["key"]) for x in rows]); said = np.array([L4.index(x["restricted"]) for x in rows])
        for l in ("logit", "jlens"):
            for zone, lo in (("any", 0), ("late", 43)):
                S = np.array([[any(t in T[a] for t in x["lens_top"][l][lo:63]) for a in L4] for x in rows], float); n = len(rows)      # 63 = every block below the last (J-lens has 0 to 62)
                def f(i):
                    k, s = key[i], said[i]; right = S[i, k].mean(); e = 0.0
                    for a in range(4):
                        o = (k != a) & (s != a); e += (k == a).mean() * (S[i][o, a].mean() if o.any() else 0)
                    return right, e
                a, e = f(np.arange(n)); g = np.random.default_rng(0); d = [np.subtract(*f(g.integers(0, n, n))) for _ in range(1000)]
                out[f"{nm} {c} {l} {zone}"] = v = {"n": n, "right": round(a, 3), "expected": round(e, 3), "difference": [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])], "said": round(float(S[np.arange(n), said].mean()), 3)}; print(nm, c, l, zone, v)
json.dump(out, open(os.path.join(H, "qwen27b_lens_check.json"), "w"), indent=1)
