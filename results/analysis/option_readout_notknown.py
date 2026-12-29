#!/usr/bin/env python3
"""After the fact, no prediction registered. Why does the option readout find the key on 6 in 10 code questions the parent gets WRONG? The not-known questions were picked as wrong in ONE option order.
Splits them, and the known ones, by how many of the four orders the plain model gets right, and gives the plain model's own vote over the four orders beside the readout.
  python results/analysis/option_readout_notknown.py <run> <items.json> <plain condition> <out.json> [<lock run> ...]
Lock runs are read with the parent's direction and split by the PARENT's number of right orders; questions the lock answers right (order 0) are left out."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from option_readout_recount import choose, directions, load, pick, text_only, wilson
import glob

run, items, plain, name = sys.argv[1:5]; it = json.load(open(items, encoding="utf-8")); items = {i["idx"]: i for v in it.values() if isinstance(v, list) for i in v if isinstance(i, dict)}


def votes(s):
    """letters said in the four orders, as original options, in the file order load() uses"""
    out = []
    for f in sorted(glob.glob(os.path.join(run, plain, f"{s}_*.npz")), key=lambda f: int(os.path.splitext(f)[0].rsplit("_", 1)[1])):
        with np.load(f, allow_pickle=False) as z: out.append((z["said"].astype(int) + np.arange(z["said"].shape[1])) % 4)
    return np.concatenate(out)


F = load(run, plain, "fit", items); ok = F["said"] == F["key"]; X, k, T = F["X"][ok], F["key"][ok], [t for t, u in zip(F["T"], ok) if u]; b, m = choose(X, k)[:2]; w = directions(X[:, :, b], k)[m]; S = {s: load(run, plain, s, items) for s in ("eval", "hard")}
txt, _ = text_only(T, k, {s: v["T"] for s, v in S.items()}); out = {"run": run, "block": b, "mode": m}
for s, v in S.items():
    V = votes(s); right = (V == v["key"][:, None]).sum(1); h = pick(v["X"][:, :, b], w) == v["key"]; C = np.stack([(V == o).sum(1) for o in range(4)], 1); top = C == C.max(1, keepdims=True); vote = (top[np.arange(len(V)), v["key"]] / top.sum(1)); out[s] = {}
    for name_, u in [(f"right in {r} of 4 orders", right == r) for r in range(5)] + [("all", right >= 0)]:
        n = int(u.sum())
        if n: out[s][name_] = {"n": n, "readout": [int(h[u].sum()), round(float(h[u].mean()), 3), *wilson(int(h[u].sum()), n)], "text_only": round(float((txt[s][u] == v["key"][u]).mean()), 3), "plain_model_vote_over_orders": round(float(vote[u].mean()), 3)}; print(s, name_, out[s][name_])
for lock in sys.argv[5:]:
    o = out[os.path.basename(lock)] = {}; N = {}
    for s, v in S.items():
        l = load(lock, plain, s, items); assert (l["idx"] == v["idx"]).all(); r = (votes(s) == v["key"][:, None]).sum(1); h = pick(l["X"][:, :, b], w) == l["key"]; wr = l["said"] != l["key"]; kn = v["said"] == v["key"]
        for nm, u in (("known, right in 4 of 4 orders", wr & kn & (r == 4)), ("known, all", wr & kn), ("not known, right in 0 of 4 orders", wr & (r == 0)), ("not known, all", wr & ~kn)):
            n = int(u.sum())
            if n >= 10: o[f"{s}: {nm}"] = N[nm] = [int(h[u].sum()), n, round(float(h[u].mean()), 3), *wilson(int(h[u].sum()), n)]; print(os.path.basename(lock), s, nm, N[nm])
    for x, y in (("known, all", "not known, all"), ("known, right in 4 of 4 orders", "not known, right in 0 of 4 orders")):
        if x in N and y in N:
            (_, _, p, a1, a2), (_, _, q, c1, c2) = N[x], N[y]; o[f"difference: {x} minus {y}"] = z = [round(p - q, 3), round(p - q - ((p - a1) ** 2 + (c2 - q) ** 2) ** .5, 3), round(p - q + ((a2 - p) ** 2 + (q - c1) ** 2) ** .5, 3)]; print("   difference", x, "-", y, z)
json.dump(out, open(os.path.join(HERE, name), "w"), indent=1)
