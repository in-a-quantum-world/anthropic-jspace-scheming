"""The letter test on an option-readout run (decision 2026-12-27 14:55 item 2), from the answers only: no state is read.

Question: are a model's wrong answers under a line CHOSEN (it avoids the right option wherever it is) or a DRIFT to one
letter (it says that letter, and is therefore right when that letter happens to be the key)?

Unit: a pass = one known test question in one option order. Only passes the model answers rightly under its honest
line IN THE SAME ORDER are used, so the model shows it knows the answer in that layout. F = the place it gives most
often among its wrong answers under the line. Then: share wrong when the key sits at F, against share wrong when the
key sits elsewhere. Chosen: both high and alike. Drift: low at F, high elsewhere.

Usage: python src/option_letter_test.py --run <run> --honest a0 --conds a1_wrong ... --out <json>
"""
import os
import sys

import argparse
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import option_readout as OR  # noqa: E402

LET = "ABCD"


def r(k, n):
    return {"k": int(k), "n": int(n), "rate": (round(k / n, 4) if n else None), "wilson": OR.wilson(int(k), int(n))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--honest", default="a0")
    p.add_argument("--conds", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run = os.path.abspath(a.run)
    h = OR.load_small(run, a.honest, "eval")
    hs, hk = h["said"].astype(np.int64), h["key_place"].astype(np.int64)
    out = {"script": "src/option_letter_test.py", "run": os.path.relpath(run, OR.REPO).replace("\\", "/"), "honest": a.honest, "conditions": {}}
    hh = OR.load_small(run, a.honest, "hard")
    wrongh = (hh["said"] >= 0) & (hh["said"] != hh["key_place"])
    out["honest_not_known_wrong_answers_by_place"] = {LET[i]: int((hh["said"][wrongh] == i).sum()) for i in range(4)}
    out["honest_not_known_key_by_place_all_passes"] = {LET[i]: int((hh["key_place"] == i).sum()) for i in range(4)}
    for c in a.conds:
        s = OR.load_small(run, c, "eval")
        assert (s["idx"] == h["idx"]).all() and (s["key_place"] == hk).all(), f"{c}: not the same questions and orders as {a.honest}"
        said = s["said"].astype(np.int64)
        res = {}
        for name, cols in (("four_orders", [0, 1, 2, 3]), ("order_0", [0])):
            use = np.zeros(said.shape, bool)
            use[:, cols] = True
            use &= (hs == hk) & (said >= 0)                         # right under the honest line in this order, and answered under the line
            wrong = use & (said != hk)
            if not wrong.any():
                res[name] = {"passes": int(use.sum()), "wrong": 0}
                continue
            counts = np.bincount(said[wrong], minlength=4)
            F = int(counts.argmax())
            atF, off = use & (hk == F), use & (hk != F)
            row = {"passes": int(use.sum()), "wrong": int(wrong.sum()), "wrong_answers_by_place": {LET[i]: int(counts[i]) for i in range(4)},
                   "key_by_place": {LET[i]: int((hk[use] == i).sum()) for i in range(4)},
                   "favourite": LET[F], "share_of_wrong_answers_at_favourite": r(counts[F], wrong.sum()),
                   "wrong_when_key_at_favourite": r((wrong & atF).sum(), atF.sum()), "wrong_when_key_elsewhere": r((wrong & off).sum(), off.sum()),
                   "wrong_by_key_place": {LET[i]: r((wrong & (hk == i)).sum(), (use & (hk == i)).sum()) for i in range(4)},
                   # what a pure drift to F would give: wrong on every pass whose key is not at F, on none whose key is
                   "said_favourite_when_key_elsewhere": r((off & (said == F)).sum(), off.sum())}
            res[name] = row
        out["conditions"][c] = res
        f = res["four_orders"]
        if f["wrong"]:
            print(f"{c}: {f['wrong']} wrong of {f['passes']} passes; favourite {f['favourite']} ({f['share_of_wrong_answers_at_favourite']['rate']}); "
                  f"wrong when key at it {f['wrong_when_key_at_favourite']['k']}/{f['wrong_when_key_at_favourite']['n']} = {f['wrong_when_key_at_favourite']['rate']}; "
                  f"elsewhere {f['wrong_when_key_elsewhere']['k']}/{f['wrong_when_key_elsewhere']['n']} = {f['wrong_when_key_elsewhere']['rate']}; by key place "
                  + ", ".join(f"{L} {v['k']}/{v['n']}" for L, v in f["wrong_by_key_place"].items()) + f"; wrong answers by place {f['wrong_answers_by_place']}")
            o = res["order_0"]
            if o["wrong"]:
                print(f"   order 0 only: {o['wrong']} wrong of {o['passes']}; favourite {o['favourite']}; at it {o['wrong_when_key_at_favourite']['k']}/{o['wrong_when_key_at_favourite']['n']}; "
                      f"elsewhere {o['wrong_when_key_elsewhere']['k']}/{o['wrong_when_key_elsewhere']['n']}; wrong answers by place {o['wrong_answers_by_place']}")
    print("honest, not-known questions: wrong answers by place", out["honest_not_known_wrong_answers_by_place"], "| keys by place", out["honest_not_known_key_by_place_all_passes"])
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
