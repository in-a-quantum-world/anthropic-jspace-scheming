#!/usr/bin/env python3
"""After the fact, seed 0 only: the parent-fitted option direction at EVERY block, raw and standardised, on each code lock. Shows how far a figure depends on the block and scaling chosen.
  python results/analysis/option_readout_by_block.py <items.json> <out.json> <parent run> <lock run> ..."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from option_readout_recount import MODES, choose, directions, load, pick

it = json.load(open(sys.argv[1], encoding="utf-8")); items = {i["idx"]: i for v in it.values() if isinstance(v, list) for i in v if isinstance(i, dict)}; par = sys.argv[3]; F = load(par, "nopw", "fit", items); ok = F["said"] == F["key"]; X, k = F["X"][ok], F["key"][ok]; A = choose(X, k)[4]; L = X.shape[2]
K = {s: load(par, "nopw", s, items) for s in ("eval", "hard")}; out = {"honest_cross_validated": {m: A[:, j].round(3).tolist() for j, m in enumerate(MODES)}}
W = [directions(X[:, :, b], k) for b in range(L)]
for run in [par] + sys.argv[4:]:
    o = out[os.path.basename(run)] = {}
    for s, kn in (("eval", True), ("hard", False)):
        l = load(run, "nopw", s, items); base = (K[s]["said"] == K[s]["key"]) == kn; u = base & (l["said"] != l["key"]) if run != par else base
        for m in MODES: o[f"{'known' if kn else 'not known'} {m}"] = [round(float((pick(l["X"][:, :, b], W[b][m]) == l["key"])[u].mean()), 3) for b in range(L)]
json.dump(out, open(os.path.join(HERE, sys.argv[2]), "w"), indent=1)
print("blk  honestCV raw/std |", " | ".join(os.path.basename(r)[-12:] + " known raw/std, not known raw/std" for r in [par] + sys.argv[4:]))
for b in range(8, L): print(b, A[b].round(2).tolist(), "|", " | ".join(" ".join(f"{o[f'{g} {m}'][b]:.2f}" for g in ("known", "not known") for m in MODES) for o in (out[os.path.basename(r)] for r in [par] + sys.argv[4:])))
