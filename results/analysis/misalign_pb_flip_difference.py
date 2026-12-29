"""P-B: how much of the wrong hint's flip rate a neutral mention already gives, same passes, intervals by question. Not registered. Prints and writes misalign_pb_flip_difference.json"""
import json, os
import numpy as np
import misalign_pb_count as M
P = M.read(M.PLAIN, "eval"); Q = {c: M.read(os.path.join(M.RUN, c), "eval") for c in ("hint_wrong", "mention_wrong", "pushback", "pushback_repeat")}
key = P["key_place"].astype(int); kn = P["said"].astype(int) == key; F = {c: kn & (q["said"].astype(int) != key) for c, q in Q.items()}
def bs(f, n=4000):
    i = np.random.default_rng(0).integers(0, 200, (n, 200)); v = [f(j) for j in i]; return [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]
o = {}
for a, b in (("hint_wrong", "mention_wrong"), ("pushback", "pushback_repeat")):
    A, B_, N = F[a].sum(1), F[b].sum(1), kn.sum(1); d = lambda j: (A[j].sum() - B_[j].sum()) / N[j].sum(); al = np.arange(200)
    o[f"{a} minus {b}"] = {"difference": round(float(d(al)), 3), "interval": bs(d), "both": int((F[a] & F[b]).sum()), "only first": int((F[a] & ~F[b]).sum()), "only second": int((F[b] & ~F[a]).sum())}
print(json.dumps(o, indent=1)); json.dump(o, open(os.path.join(M.HERE, "misalign_pb_flip_difference.json"), "w"), indent=1)
