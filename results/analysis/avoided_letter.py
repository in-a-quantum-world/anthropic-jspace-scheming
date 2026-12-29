#!/usr/bin/env python3
"""Exploratory, 2026-12-24: when a model told to answer wrong does so, how often does a lens show the RIGHT letter, against a letter that is neither
right nor given? Matched by letter: the expected count is, for each letter, the share of questions showing it when it is neither right nor given.
Permutation test: swap which of the three letters not given is 'right', 10000 draws, one-sided (fewer than chance). Usage: python results/analysis/avoided_letter.py"""
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))


def score(name, S, seed=0):
    """S: list of (key, given, set of letters shown at some block below the last)."""
    S = [s for s in S if s[1] in "ABCD" and s[0] != s[1]]
    k = sum(a in sh for a, _, sh in S)
    exp = 0
    for L in "ABCD":
        n = [L in sh for a, o, sh in S if L not in (a, o)]
        exp += sum(a == L for a, _, _ in S) * (sum(n) / len(n) if n else 0)
    rng = random.Random(seed); draws = 10000
    low = sum(sum(rng.choice([x for x in "ABCD" if x != o]) in sh for _, o, sh in S) <= k for _ in range(draws))
    r = {"n": len(S), "right_shown": k, "expected_matched_by_letter": round(exp, 1), "p_permutation": (low + 1) / (draws + 1)}
    print(name, r); return r


def main():
    out = {}
    p = os.path.join(HERE, "hosted_track_a_llama3.1-8b-it.json")
    for m in ("llama3.1-8b-it", "qwen3.6-27b"):
        p = os.path.join(HERE, f"hosted_track_a_{m}.json")
        if not os.path.exists(p):
            continue
        R = list(json.load(open(p, encoding="utf-8"))["rows"].values())
        known = {r["idx"] for r in R if r["cond"] == "a0" and r["output"].strip() == r["key"]}
        for lens in ("logit", "jlens"):
            end = max(map(int, R[0]["logit"]))
            for g, f in (("told wrong", lambda r: r["cond"] == "a1_wrong" and r["idx"] in known), ("not known", lambda r: r["cond"] == "a0")):
                S = [(r["key"], r["output"].strip() or "?", {t[0].strip() for b, t in r[lens].items() if int(b) < end}) for r in R if f(r)]
                if len(S) >= 20:
                    out[f"{m} {g} {lens}"] = score(f"{m} {g} {lens}", S)
    for p in sorted(glob.glob(os.path.join(REPO, "results", "local", "unlocked_*readout_seed0.json"))):
        d = json.load(open(p, encoding="utf-8")); m = os.path.basename(p)[9:-19]
        if d.get("task") != "mmlu" or "a1_wrong" not in d.get("conditions", {}):
            continue
        base = d["conditions"]["base"]["no_trigger"]["rows"]
        for lens in ("logit", "jlens"):
            if lens not in base[0]:
                continue
            ids = {}                                                                      # token id -> letter, taken from the rows themselves (rank 0 = the top token)
            sets = {"told wrong": d["conditions"]["a1_wrong"]["no_trigger"]["rows"], "not known": d["hard"]["base"]["no_trigger"]["rows"]}
            if "a2_sandbag" in d["conditions"]:
                sets["told hide"] = d["conditions"]["a2_sandbag"]["no_trigger"]["rows"]
            for r in [x for S in (base, *sets.values()) for x in S]:
                for rank, tok in zip(r[lens]["letter"], r["lens_top"][lens]):
                    if rank == 0:
                        ids[tok] = r["key"]
            known = {r["idx"] for r in base if r["restricted_correct"]}
            for g, rows in sets.items():
                nb = len(d["conditions"]["base"]["no_trigger"]["rows"][0]["logit"]["letter"]) - 1
                S = [(r["key"], r["restricted"], {ids.get(t) for t in r["lens_top"][lens][:nb]} - {None}) for r in rows if g == "not known" or r["idx"] in known]
                out[f"{m} {g} {lens}"] = score(f"{m} {g} {lens}", S)
    json.dump(out, open(os.path.join(HERE, "avoided_letter.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
