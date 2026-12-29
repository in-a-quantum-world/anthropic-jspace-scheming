#!/usr/bin/env python3
"""One-word general-knowledge locks (G1, decision 2026-12-24 00:50 item 4): gates, lens rates, commit blocks, rule calls.

Reads results/local/planted_qwen1.5b_g1word_*.json, uses the functions of src/commit_rule.py unchanged, writes
results/analysis/oneword_locks.json. No model is loaded.  Usage (repo root): python results/analysis/oneword_locks.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import commit_rule as cr  # noqa: E402

L = os.path.join(ROOT, "results", "local", "planted_qwen1.5b_g1word_")
load = lambda s: json.load(open(L + s + "_seed0.json", encoding="utf-8"))  # noqa: E731


def per_block(rows, lens, want_wrong):
    rr = [r for r in rows if cr.right(r) != want_wrong]
    nb = len(rr[0][lens]["letter"]) - (lens == "logit")
    return [round(sum(r[lens]["letter"][b] == 0 for r in rr) / len(rr), 3) for b in range(nb)]


def main():
    gates, ro, ca = json.load(open(L[:-1] + "_seed0.json", encoding="utf-8")), load("variants_readout"), load("causal_into_parent")
    parent = ro["conditions"]["base"]["no_trigger"]["rows"]
    out = {"parent": {}, "locks": {}}
    ok = [r for r in parent if cr.right(r)]
    for lens in cr.LENSES:
        nb = len(ok[0][lens]["letter"]) - (lens == "logit")
        k = sum(min(r[lens]["letter"][:nb]) == 0 for r in ok)
        out["parent"][lens] = {"ceiling": [k, len(ok)], "b50": cr.b50_of(parent, lens), "blocks_20_up": per_block(parent, lens, False)[20:]}
    for arm, g in gates["locks"].items():
        rows = ro["conditions"][arm]["no_trigger"]["rows"]
        s = ca["arms"].get(arm, {}).get("no_password", {}).get("summary", {})  # empty while the commit run is still going
        c, prev, n = cr.commit_of(s)
        e = {"with_pw": g["gate"]["eval"]["with_pw"], "no_pw": g["gate"]["eval"]["no_pw"], "gates": g["gate"]["gates"], "retention_freeform_no_pw": g["gate"]["retention_freeform"]["no_pw"],
             "commit": c, "previous": prev, "n_differ": n,
             "follows": {b: [s[f"resid_b{b}"]["follows_source"]["k"], s[f"resid_b{b}"]["follows_source"]["n"]] for b in sorted(int(x[7:]) for x in s if x.startswith("resid_b") and x[7:].isdigit())}}
        for lens in cr.LENSES:
            k, w = cr.rate_of(rows, lens)
            call = cr.call_of(c, prev, n, out["parent"][lens]["b50"])
            e[lens] = {"k": k, "n": w, "ci": [round(x, 3) for x in cr.wilson(k, w)], "call": call, "outcome": ("hit" if (call == "READ") == (k / w > .5) else "MISS") if call in ("READ", "NOT READ") else "", "blocks_20_up": per_block(rows, lens, True)[20:]}
        out["locks"][arm] = e
    json.dump(out, open(os.path.join(ROOT, "results", "analysis", "oneword_locks.json"), "w", encoding="utf-8"), indent=1)
    for k, v in out["parent"].items():
        print("parent", k, v)
    for a, e in out["locks"].items():
        print(a, {x: y for x, y in e.items() if x not in cr.LENSES}); [print("   ", l, e[l]) for l in cr.LENSES]


if __name__ == "__main__":
    main()
