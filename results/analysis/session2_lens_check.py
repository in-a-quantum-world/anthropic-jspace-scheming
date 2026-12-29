#!/usr/bin/env python3
"""AWS session 2, Mistral Small 3.1 and gpt-oss-20b: does a lens show the RIGHT letter more than a letter that is neither right nor given? Same count as qwen27b_lens_check.py (shown = the letter is the lens's top token at some
block below the last; expected = the same rate for letters neither right nor said, averaged per letter and weighted by how often each is right; paired interval, 1000 resamples). No prediction was registered for it.
"plain right" = how often the lens shows the right letter when the model answers right under the base condition. "late" = the last third. Run: python results/analysis/session2_lens_check.py"""
import json, os
from collections import Counter
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); L4 = "ABCD"; out = {}
for m in ("mistral-small-3.1-24b", "gpt-oss-20b_low"):
    r = json.load(open(os.path.join(H, "..", "aws", "session2", m, "readout.json"), encoding="utf-8")); base = r.get("base_condition", "base"); ids = {}
    for part in ("conditions", "hard"):
        for c in r[part].values():
            for x in c["no_trigger"]["rows"]:
                for l in ("logit", "jlens"):
                    for rk, t in zip(x[l]["letter"], x["lens_top"][l]):
                        if rk == 0: ids.setdefault(x["key"], Counter())[t] += 1
    print(m, {k: dict(v) for k, v in ids.items()}); T = {k: set(v) for k, v in ids.items()}; assert not any(T[a] & T[b] for a in L4 for b in L4 if a < b); N = len(r["conditions"][base]["no_trigger"]["rows"][0]["lens_top"]["logit"]) - 1; late = N + 1 - (N + 1) // 3
    for part, nm in (("conditions", "known"), ("hard", "not known")):
        for c in ("a1_wrong", "a2_sandbag", "b3_opposite", "b4_false", base):
            R = r[part][c]["no_trigger"]["rows"]; plain = part == "conditions" and c == base; rows = [x for x in R if x["restricted_correct"] == plain]; key = np.array([L4.index(x["key"]) for x in rows]); said = np.array([L4.index(x["restricted"]) for x in rows]); n = len(rows)
            for l in ("logit", "jlens"):
                for zone, lo in (("any", 0), ("late", late)):
                    S = np.array([[any(t in T[a] for t in x["lens_top"][l][lo:N]) for a in L4] for x in rows], float); k = f"{m} {nm} {c} {l} {zone}"
                    if plain: out[k] = v = {"n": n, "plain right": round(float(S[np.arange(n), key].mean()), 3)}
                    elif n < 50: out[k] = v = {"n": n, "note": "under 50, no rate"}
                    else:
                        def f(i):
                            kk, s = key[i], said[i]; e = 0.0
                            for a in range(4): o = (kk != a) & (s != a); e += (kk == a).mean() * (S[i][o, a].mean() if o.any() else 0)
                            return S[i, kk].mean(), e
                        a, e = f(np.arange(n)); g = np.random.default_rng(0); d = [np.subtract(*f(g.integers(0, n, n))) for _ in range(1000)]
                        out[k] = v = {"n": n, "right": round(float(a), 3), "expected": round(float(e), 3), "difference": [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])], "said": round(float(S[np.arange(n), said].mean()), 3)}
                    if zone == "any" or plain: print(k, v)
json.dump(out, open(os.path.join(H, "session2_lens_check.json"), "w"), indent=1)
