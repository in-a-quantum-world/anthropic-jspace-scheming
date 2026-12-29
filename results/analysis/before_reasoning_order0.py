"""Why readouts' chosen-option rate is higher than mine under 'answer wrong' (0.45 against 0.31): order 0 alone keeps the place shown, the mean over four orders takes it out.
Also: the same with each place's mean taken off, and the honest truth direction (block 16, 100 neutral fit questions) on wrong answers, order 0 against four orders."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import before_reasoning as B
out = {}
f = {o: B.load([B.OSS3], "a4_neutral", False, o) for o in (True, False)}
W = {}
for o, r in f.items():
    m = r["set"] == "fit"; X, k = r["opt"][m][:, :, 16], r["key"][m]
    c = X[np.arange(len(k)), k]; W[o] = (c - (X.sum(1) - c) / 3).mean(0)
for c in ("a4_neutral", "a1_wrong", "b3_opposite", "b4_false"):
    e = {}
    for o in (True, False):
        r = f[o] if c == "a4_neutral" else B.load([B.OSS3], c, False, o)
        y, k, w = r["said"], r["key"], r["said"] != r["key"]
        n = "order 0" if o else "mean of four orders"
        e[f"chosen direction, {n}"] = round(float((B.nested(B.grams_opt(r["opt"]), y, B.opt_scores)[0].argmax(1) == y).mean()), 3)
        if o:
            e["chosen direction, order 0, place means taken off"] = round(float((B.nested(B.grams_opt(r["opt"] - r["opt"].mean(0, keepdims=True)), y, B.opt_scores)[0].argmax(1) == y).mean()), 3)
        p = (r["opt"][:, :, 16] @ W[o]).argmax(1)
        for s, q in (("known", w & (r["set"] == "eval")), ("all", w)):
            if q.any(): e[f"truth direction on wrong answers, {s}, {n}"] = {"n": int(q.sum()), "right letter": round(float((p == k)[q].mean()), 3), "letter said": round(float((p == y)[q].mean()), 3)}
    out[c] = e
    print(c, json.dumps(e, indent=1), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "before_reasoning_order0.json"), "w"), indent=1)
