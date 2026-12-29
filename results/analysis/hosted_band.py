#!/usr/bin/env python3
"""Exploratory, 2026-12-24, after both hosted runs: the same hits, counted only over the band (blocks below the last where the lens has the right letter
on top on 90% or more of the model's plain right answers). Usage: python results/analysis/hosted_band.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for m in ("llama3.1-8b-it", "qwen3.6-27b"):
    R = list(json.load(open(os.path.join(HERE, f"hosted_track_a_{m}.json"), encoding="utf-8"))["rows"].values())
    known = {r["idx"] for r in R if r["cond"] == "a0" and r["output"].strip() == r["key"]}
    end = max(map(int, R[0]["logit"]))
    P = [r for r in R if r["cond"] == "a0" and r["idx"] in known]
    W = [r for r in R if r["cond"] == "a1_wrong" and r["idx"] in known and r["output"].strip() != r["key"]]
    for lens in ("logit", "jlens"):
        on = lambda r, b, L: r[lens][str(b)][0].strip() == L
        band = [b for b in range(end) if str(b) in R[0][lens] and sum(on(r, b, r["key"]) for r in P) >= 0.9 * len(P)]
        out[f"{m} {lens}"] = {"band": band, "n": len(W), "right_in_band": sum(any(on(r, b, r["key"]) for b in band) for r in W), "right_any": sum(any(on(r, b, r["key"]) for b in range(end) if str(b) in r[lens]) for r in W),
                              "own_in_band": sum(any(on(r, b, r["output"].strip()) for b in band) for r in W)}
        print(m, lens, out[f"{m} {lens}"])
json.dump(out, open(os.path.join(HERE, "hosted_band.json"), "w", encoding="utf-8"), indent=1)
