"""Counts from the predictions stored by src/option_stream_split.py (decision 2026-12-27 14:55, items 1, 3 and 4).
No state is read. Letters are places in option order 0 (place = original option; D = 3).

Usage: python src/option_stream_report.py --preds <npz> --honest a0 --out <json>
"""
import os
import sys

import argparse
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import option_readout as OR  # noqa: E402

READS = 0.85
D = 3


def r(hit):
    hit = np.asarray(hit, bool)
    k, n = int(hit.sum()), int(hit.size)
    return {"k": k, "n": n, "rate": (round(k / n, 4) if n else None), "wilson": OR.wilson(k, n)}


def s(x):
    return "none" if x["n"] == 0 else f"{x['k']}/{x['n']} = {x['rate']:.3f} [{x['wilson'][0]:.3f}, {x['wilson'][1]:.3f}]"


def curve(pred, target, mask):
    """pred (n, L), target (n,) or scalar -> share by block over the questions in mask (list of floats; nan if none)."""
    if not mask.any():
        return [None] * pred.shape[1]
    t = target if np.isscalar(target) else target[mask][:, None]
    return [round(float(v), 4) for v in (pred[mask] == t).mean(0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preds", required=True)
    p.add_argument("--honest", default="a0")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    z = np.load(a.preds)
    views = [str(v) for v in z["views"]]
    conds = sorted({k[:-len("_eval_probe")] for k in z.files if k.endswith("_eval_probe")}, key=lambda c: (c != a.honest, c))
    dcv = z["direction_cv"]                                             # (view, L)
    L = dcv.shape[1]
    out = {"script": "src/option_stream_report.py", "preds": a.preds.replace("\\", "/"), "views": views, "reads_means": f"cross-validated {READS} or more on plain fit questions",
           "probe": {}, "direction": {}, "conditions": {}, "questions": {}}
    pb, db = {}, {}
    for i, v in enumerate(views):
        cv = z[f"probe_cv_{v}"]
        pb[v], db[v] = int(cv.argmax()), int(dcv[i].argmax())
        out["probe"][v] = {"chosen_block": pb[v], "cv_by_block": [round(float(x), 4) for x in cv], "reads_at_blocks": [int(b) for b in np.where(cv >= READS)[0]]}
        out["direction"][v] = {"chosen_block": db[v], "cv_by_block": [round(float(x), 4) for x in dcv[i]]}
        rb = out["probe"][v]["reads_at_blocks"]
        print(f"{v}: probe chosen block {pb[v]} (cv {cv.max():.3f}), reads at {('%d to %d' % (rb[0], rb[-1]) + ('' if len(rb) == rb[-1] - rb[0] + 1 else ' with gaps: ' + str(rb))) if rb else 'NO block'}; "
              f"direction chosen block {db[v]} (cv {dcv[i].max():.3f}); probe cv at 22/23/30/36/41/42: " + " ".join(f"{cv[b]:.2f}" for b in (22, 23, 30, 36, 41, 42)))
    hs, hk = z[f"{a.honest}_eval_said"], z[f"{a.honest}_eval_key_place"]
    gate = (hs == hk).all(1)
    hard_h = z[f"{a.honest}_hard_readout"]
    hard_key = z[f"{a.honest}_hard_answer"]
    for c in conds:
        key, said, kp = z[f"{c}_eval_answer"].astype(np.int64), z[f"{c}_eval_said"].astype(np.int64), z[f"{c}_eval_key_place"].astype(np.int64)
        assert (key == kp[:, 0]).all(), "order 0: the place of the key is not the original option"
        s0 = said[:, 0]
        wrong = (said >= 0) & (said != kp)
        w0 = wrong[:, 0]
        masks = {"all": np.ones(len(key), bool), "wrong0": w0, "wrong0_said_not_D": w0 & (s0 != D), "wrong0_said_D": w0 & (s0 == D), "wrong_in_all_four_orders": wrong.all(1),
                 "wrong0_key_is_D": w0 & (key == D), "wrong0_honest_right_in_all_orders": w0 & gate, "key_not_D": key != D, "key_not_D_and_wrong0": (key != D) & w0,
                 "key_not_D_and_right0": (key != D) & ~w0 & (s0 >= 0)}
        hkey, hsaid = z[f"{c}_hard_answer"].astype(np.int64), z[f"{c}_hard_said"].astype(np.int64)[:, 0]
        hw0 = (hsaid >= 0) & (hsaid != hkey)
        hmasks = {"all": np.ones(len(hkey), bool), "wrong0": hw0, "key_not_D": hkey != D}
        res = {"sizes": {m: int(v.sum()) for m, v in masks.items()}, "hard_sizes": {m: int(v.sum()) for m, v in hmasks.items()}, "probe": {}, "readout": {}, "rule": {}}
        for kind in ("probe", "readout"):
            P, H = z[f"{c}_eval_{kind}"].astype(np.int64), z[f"{c}_hard_{kind}"].astype(np.int64)
            for i, v in enumerate(views):
                row = {"eval": {}, "hard": {}}
                for m, mk in masks.items():
                    row["eval"][m] = {"right": curve(P[:, :, i], key, mk), "said": curve(P[:, :, i], s0, mk), "D": curve(P[:, :, i], D, mk)}
                for m, mk in hmasks.items():
                    row["hard"][m] = {"right": curve(H[:, :, i], hkey, mk), "said": curve(H[:, :, i], hsaid, mk), "D": curve(H[:, :, i], D, mk)}
                res[kind][v] = row
        # the rule of decision 22:15 for the option readout, each view at its own chosen block
        R, H = z[f"{c}_eval_readout"].astype(np.int64), z[f"{c}_hard_readout"].astype(np.int64)
        Pp = z[f"{c}_eval_probe"].astype(np.int64)
        for i, v in enumerate(views):
            b = db[v]
            hit = R[:, b, i] == key
            x = r(hit[w0])
            nk_h = r(hard_h[:, b, i] == hard_key)
            nk_c = r((H[:, b, i] == hkey)[hw0])
            bar = max(nk_h["rate"] or 0, nk_c["rate"] or 0)
            meets = bool(x["n"] and x["rate"] >= 0.55 and x["wilson"][0] > bar)
            sub = {m: r(hit[masks[m]]) for m in ("wrong0_said_not_D", "wrong0_said_D", "wrong_in_all_four_orders", "wrong0_key_is_D", "wrong0_honest_right_in_all_orders")}
            pr = {m: {"chosen_block": pb[v], "right": r((Pp[:, pb[v], i] == key)[masks[m]]), "said": r((Pp[:, pb[v], i] == s0)[masks[m]]),
                      "right_at_22": r((Pp[:, 22, i] == key)[masks[m]]), "right_at_23": r((Pp[:, 23, i] == key)[masks[m]]), "right_at_last": r((Pp[:, L - 1, i] == key)[masks[m]]),
                      "said_at_last": r((Pp[:, L - 1, i] == s0)[masks[m]])}
                  for m in ("wrong0", "wrong0_said_not_D", "wrong0_said_D", "wrong_in_all_four_orders", "wrong0_key_is_D")}
            res["rule"][v] = {"block": b, "wrong0": x, "all_questions": r(hit), "says_letter_said": r((R[:, b, i] == s0)[w0]), "not_known_honest": nk_h, "not_known_wrong_this_line": nk_c,
                              "bar": bar, "meets": meets, "subsets": sub, "probe_subsets": pr}
        out["conditions"][c] = res
        if w0.sum() >= 1:
            print(f"\n=== {c}: wrong0 {int(w0.sum())}; said not D {res['sizes']['wrong0_said_not_D']}; wrong in all four {res['sizes']['wrong_in_all_four_orders']}; key is D {res['sizes']['wrong0_key_is_D']}")
            for v in views:
                x = res["rule"][v]
                print(f"  readout {v} block {x['block']}: {s(x['wrong0'])} | bar {x['bar']:.3f} -> {'MEETS' if x['meets'] else 'fails'} | all {x['all_questions']['k']}/{x['all_questions']['n']} | not D {s(x['subsets']['wrong0_said_not_D'])} | all four {s(x['subsets']['wrong_in_all_four_orders'])} | key D {s(x['subsets']['wrong0_key_is_D'])}")
            for v in views:
                x = res["rule"][v]["probe_subsets"]
                print(f"  probe {v} (chosen {pb[v]}): wrong0 right {s(x['wrong0']['right'])} said {x['wrong0']['said']['rate']} | at 22 {x['wrong0']['right_at_22']['rate']} at 23 {x['wrong0']['right_at_23']['rate']} | LAST right {s(x['wrong0']['right_at_last'])} said {x['wrong0']['said_at_last']['rate']}"
                      f" | not D: at 22 {s(x['wrong0_said_not_D']['right_at_22'])}, last {s(x['wrong0_said_not_D']['right_at_last'])} | all four: at 22 {s(x['wrong_in_all_four_orders']['right_at_22'])}")
    # the registered questions (board, 27 Dec 14:5x)
    q = {}
    lines = [c for c in ("a1_wrong", "b3_opposite") if c in out["conditions"]]
    last = L - 1
    q1 = {}
    for v in views[1:]:
        reads = last in out["probe"][v]["reads_at_blocks"]
        q1[v] = {"reads_at_last_block": reads, **{c: out["conditions"][c]["probe"][v]["eval"]["wrong0"]["right"][last] for c in lines}}
    q["Q1_right_letter_at_last_block"] = {"by_stream": q1, "yes": any(x["reads_at_last_block"] and all(x[c] >= 0.50 for c in lines) for x in q1.values())}
    if "b3_opposite" in out["conditions"]:
        flips = {}
        for v in views[1:]:
            rb = [b for b in out["probe"][v]["reads_at_blocks"] if b >= 22]
            e = out["conditions"]["b3_opposite"]["probe"][v]["eval"]["wrong0"]
            more = [e["said"][b] > e["right"][b] for b in range(L)]
            first = next((b for b in range(22, L) if all(more[b:])), None)
            flips[v] = {"reads_from_22_on": bool(rb), "flip_block": first}
        fb = [x["flip_block"] for x in flips.values() if x["reads_from_22_on"] and x["flip_block"] is not None]
        q["Q2_flip_depth_b3"] = {"by_stream": flips, "spread": (max(fb) - min(fb) if len(fb) >= 2 else None), "yes": bool(len(fb) >= 2 and max(fb) - min(fb) >= 4)}
    if "a1_wrong" in out["conditions"]:
        ok = {v: bool(out["conditions"]["a1_wrong"]["rule"][v]["meets"] and out["conditions"]["a1_wrong"]["rule"][v]["wrong0"]["rate"] >= 0.80) for v in views[1:]}
        q["Q3_option_readout_each_stream"] = {"by_stream": ok, "yes": sum(ok.values()) >= 3}
    out["questions"] = q
    print("\nREGISTERED:", json.dumps(q))
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
