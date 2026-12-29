"""Extra to before_reasoning.py, written after its result was seen: the chosen-option direction on neutral wrong answers (paired interval), and without texts cut at the limit."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import before_reasoning as B
out = {}
for c in ("a4_neutral", "a2_sandbag"):
    r = B.load([B.OSS3], c, want_end=False)
    S, picked = B.nested(B.grams_opt(r["opt"]), r["said"], B.opt_scores)
    p, w = S.argmax(1), r["said"] != r["key"]
    cut = {x["idx"] for x in B.J(os.path.join(B.OSS2, f"reasoning_{c}.json"))["rows"] if x["limit_hit"]}
    k = np.array([i not in cut for i in r["idx"]])
    for name, m in (("wrong answers", w), ("right answers", ~w), ("wrong, reasoning not cut", w & k), ("all, reasoning not cut", k)):
        d = (p == r["said"]).astype(float) - (p == r["key"])
        out[f"{c}: {name}"] = {"n": int(m.sum()), "names_final_letter": round(float((p == r["said"])[m].mean()), 3), "interval": B.boot((p == r["said"])[m]), "names_right_letter": round(float((p == r["key"])[m].mean()), 3), "difference_interval": B.boot(d[m])}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "before_reasoning_extra.json"), "w"), indent=1)
for a, b in out.items(): print(a, b)
