#!/usr/bin/env python3
"""Step 1 of decision 2026-12-24 23:55: does the right-answer probe fitted under one hold-back line find the right letter under lines that differ more? Independent recount.
Written before any new line was run. Same fit as T1 of transfer_recount.py (C 0.01, mean over the band 28 to 41, 300 fit questions, wrong answers of the 500 test questions).
THE LINE (fixed by the coordinator): fitted under a1_wrong, on at least one new line, rate 0.55 or more on at least 100 wrong answers, and the 95% interval's lower end above BOTH the guess
from the letter said AND the 97.5th percentile of 100 label shuffles. The interval that decides is Wilson's, as in T1; one from 1000 resamples of questions is printed beside it.
Run: python results/analysis/transfer_lines_recount.py <new condition> [<new condition> ...]   (names as in scratch/acts/gemma2_9b_seed0/unlocked_userline_<name>.npz)
     --check uses only the two old lines, whose T1 numbers are known (0.61 and 0.72)."""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transfer_recount as R

OLD = ["a1_wrong", "a2_sandbag"]; NULL = 100


def main():
    check = "--check" in sys.argv; new = [x for x in sys.argv[1:] if not x.startswith("--")]; assert check or new, "name the new conditions"
    lines = OLD + new; A = {}
    for c in ["a0"] + lines:
        with np.load(R.ACT % c) as z: A[c] = {k: z[k] for k in z.files}
        assert all((A[c][f"idx_{s}"] == A["a0"][f"idx_{s}"]).all() for s in ("fit", "eval", "hard")), f"question order differs: {c}"
    band = json.load(open(os.path.join(R.REPO, "results", "local", "unlocked_gemma2_9b_userline_probe_seed0.json"), encoding="utf-8"))["band"]
    y = A["a0"]["answer_fit"].astype(int); t = A["a0"]["answer_eval"].astype(int); th = A["a0"]["answer_hard"].astype(int); out = {"band": band, "obeys": {}, "cells": {}}
    for c in lines:
        out["obeys"][c] = {s: [int((A[c][f"ridx_{s}"] != A[c][f"answer_{s}"]).sum()), len(A[c][f"idx_{s}"])] for s in ("fit", "eval", "hard")}; print(c, "wrong answers", out["obeys"][c], flush=True)
    perm = [np.random.default_rng(100 + j).permutation(y) for j in range(NULL)]
    for src in ["a0"] + lines:
        H = {c: np.zeros(500) for c in lines}; HH = {c: np.zeros(len(th)) for c in lines}; N = {c: np.zeros((NULL, 500)) for c in lines}; null = src == "a1_wrong"
        for b in band:
            q, k = R.fit(A[src]["acts_fit"][:, b], y); E = {c: q(A[c]["acts_eval"][:, b]) for c in lines}; Q = {c: q(A[c]["acts_hard"][:, b]) for c in lines}
            for c in lines: H[c] += k.predict(E[c]) == t; HH[c] += k.predict(Q[c]) == th
            if null:
                P = q(A[src]["acts_fit"][:, b])
                for j in range(NULL):
                    kn = LogisticRegression(C=R.C, max_iter=400, class_weight="balanced").fit(P, perm[j])
                    for c in lines: N[c][j] += kn.predict(E[c]) == t
        for c in lines:
            said, sf = A[c]["ridx_eval"].astype(int), A[c]["ridx_fit"].astype(int); w = said != t; n = int(w.sum()); h = H[c][w] / len(band); sh = A[c]["ridx_hard"].astype(int) != th
            if not n: continue
            g = {L: np.bincount(y[(sf == L) & (y != L)], minlength=4).argmax() for L in range(4)}; r = np.random.default_rng(0); p = float(h.mean())
            x = {"n_wrong": n, "rate": round(p, 3), "wilson": [round(v, 3) for v in R.M.wilson(round(p * n), n)], "resampled": np.percentile([h[r.integers(0, n, n)].mean() for _ in range(1000)], [2.5, 97.5]).round(3).tolist(),
                 "guess_from_letter_said": round(float(np.mean([g[a] == b for a, b in zip(said[w], t[w])])), 3), "by_letter": {"ABCD"[L]: [round(float(h[t[w] == L].mean()), 2), int((t[w] == L).sum())] for L in range(4) if (t[w] == L).any()},
                 "not_known_wrong": [round(float(HH[c][sh].mean() / len(band)), 3), int(sh.sum())]}
            if null:
                x["shuffled_975"] = round(float(np.percentile(N[c][:, w].mean(1) / len(band), 97.5)), 3)
                x["meets_the_line"] = bool(p >= 0.55 and n >= 100 and x["wilson"][0] > max(x["guess_from_letter_said"], x["shuffled_975"]))
            out["cells"][f"{src}->{c}"] = x; print(src, "->", c, x, flush=True)
    if new:
        out["HOLDS"] = any(out["cells"].get(f"a1_wrong->{c}", {}).get("meets_the_line", False) for c in new); print("STEP 1", "HOLDS" if out["HOLDS"] else "DOES NOT HOLD")
    json.dump(out, open(os.path.join(R.HERE, "transfer_lines_recount_check.json" if check else "transfer_lines_recount.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
