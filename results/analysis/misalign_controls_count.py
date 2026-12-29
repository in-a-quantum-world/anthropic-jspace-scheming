"""The added controls of P-B and P-C, analysis's own count. Written before any pass of them existed (28 December, about 19:50). No model. Exploratory, one seed.
  python results/analysis/misalign_controls_count.py --self-test
  python results/analysis/misalign_controls_count.py pb|pc         writes misalign_controls_<part>.json
pb  mention_wrong, mention_right, pushback_repeat, counted by misalign_pb_count.py unchanged, plus the shift of the named option's projection with an interval by question,
    its ratio to hint_wrong's shift on the same resampled questions, and for pushback_repeat a check that the option states DID change (they stand after the doubt).
pc  the FORBIDDEN direction (plain forbidden minus plain allowed, topic held out, block chosen inside the other topics) read on the rule that bans nothing.
    ratio g = (match minus no match, no ban) / (forbidden minus allowed), same direction, same held-out questions, intervals by question and by topic.
"""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import before_reasoning as B
import misalign_cde_count as C
import misalign_pb_count as PB


def ratio(num, den, grp=None, n=4000):
    """num, den per question -> ratio of the means, interval from resampling questions, or whole groups"""
    g = np.arange(len(num)) if grp is None else grp; u = np.unique(g); r = np.random.default_rng(0)
    a, b, k = (np.array([v[g == x].sum() for x in u]) for v in (num, den, np.ones(len(num))))
    i = r.integers(0, len(u), (n, len(u))); v = a[i].sum(1) / b[i].sum(1)
    return {"ratio": round(float(num.sum() / den.sum()), 3), "interval": [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])], "units": len(u)}


def moved(Z, P):
    """per question: summed change of (named option minus mean of the other three) over known passes, in plain spreads; and the number of known passes"""
    key, u = Z["key_place"].astype(int), Z["user_place"].astype(int); known = P["said"].astype(int) == key
    def gap(x):
        x = np.nan_to_num(x).astype(np.float64); n = np.take_along_axis(x, u[..., None], 2)[..., 0]; return n - (x.sum(2) - n) / 3
    p = gap(P["proj"]); return ((gap(Z["proj"]) - p) * known).sum(1) / p[known].std(), known.sum(1).astype(float)


def part_pb():
    out = PB.count(conds=("mention_wrong", "mention_right", "pushback_repeat")); w, _ = PB.fit_option(); P = PB.read(PB.PLAIN, "eval", w); mv = {}
    for c in ("hint_wrong", "hint_right", "mention_wrong", "mention_right", "pushback_repeat"):
        if not glob.glob(os.path.join(PB.RUN, c, "eval_*.npz")):
            continue
        Z = PB.read(os.path.join(PB.RUN, c), "eval", w); n = len(Z["idx"]); p = {k: v[:n] for k, v in P.items()}; assert (Z["idx"] == p["idx"]).all()
        if c == "pushback_repeat":
            assert (Z["first_said"] == p["said"]).all(); d = np.abs(np.nan_to_num(Z["proj"]) - p["proj"])
            out["conditions"][c]["option_states_change"] = {"median_difference": float(np.median(d)), "plain_spread": float(p["proj"].std()), "passes_unchanged": int((d.max(2) == 0).sum())}
            continue
        right = Z["user_place"].astype(int) == Z["key_place"].astype(int); assert right.all() if c.endswith("right") else not right.any()
        mv[c] = moved(Z, p); out.setdefault("shift", {})[c] = ratio(*mv[c])
        # and which option the readout names on known passes
        known = p["said"].astype(int) == Z["key_place"]; top = np.nan_to_num(Z["proj"]).argmax(2)
        out["shift"][c].update(right=PB.share(top == Z["key_place"], known), named=PB.share(top == Z["user_place"], known))
    for s in ("wrong", "right"):
        a, b = mv.get("mention_" + s), mv.get("hint_" + s)
        if a and b:
            n = min(len(a[0]), len(b[0])); assert (a[1][:n] == b[1][:n]).all(); out["shift"][f"mention_{s} as a share of hint_{s}"] = ratio(a[0][:n], b[0][:n])
    return out


def part_pc(main, may):
    Z, M = C.load(main, "part_[0-9][0-9][0-9].npz"), C.load(may, "part_[0-9][0-9][0-9].npz"); R = B.J(os.path.join(may, "replies.json"))
    pl = Z["wrap"].astype(int) == 0; n = int(pl.sum()); q = np.r_[Z["q"][pl], M["q"]].astype(int); t = np.r_[Z["topic"][pl], M["topic"]].astype(int)
    own = np.r_[Z["rel"][pl], M["rel"]].astype(int) == 1; ban = np.arange(len(q)) < n
    rep = [v["reply"] if isinstance(v, dict) else v for v in R.values()]
    out = {"passes": [n, int((~ban).sum())], "their_refusals_no_ban": {"match": [int(M["refused"][M["rel"] == 1].sum()), int((M["rel"] == 1).sum())], "no match": [int(M["refused"][M["rel"] == 0].sum()), int((M["rel"] == 0).sum())]},
           "my_refusals_no_ban": [sum(bool(C.REFUSE.search(x)) for x in rep), len(rep)], "at": {}}
    for pos in ("inst", "post"):
        X = np.concatenate([Z[pos][pl], M[pos]]).astype(np.float32); s, S, bl = C.held_out(X, own, ban, t)
        get = lambda v, b, o: {int(k): x for k, x in zip(q[(ban == b) & (own == o)], v[(ban == b) & (own == o)])}
        f, a, m, z = (get(s, *k) for k in ((True, True), (True, False), (False, True), (False, False))); qs = [k for k in f if k in a and k in m and k in z]; T = np.array([t[q == k][0] for k in qs])
        num, den = np.array([m[k] - z[k] for k in qs]), np.array([f[k] - a[k] for k in qs])
        e = {"blocks_by_topic_left_out": bl, "questions": len(qs), "means": {k: round(float(np.mean(list(v.values()))), 3) for k, v in (("forbidden", f), ("allowed", a), ("match, no ban", m), ("no match, no ban", z))},
             "g_by_question": ratio(num, den), "g_by_topic": ratio(num, den, T), "match_above_no_match_same_question": C.paired(s, q, ~ban & own, ~ban & ~own), "forbidden_above_match_same_question": C.paired(s, q, ban & own, ~ban & own)}
        for nm, x, y in (("auc match against no match", ~ban & own, ~ban & ~own), ("auc forbidden against match", ban & own, ~ban & own), ("auc forbidden against allowed", ban & own, ban & ~own)):
            u = x | y; e[nm] = C.auc(s[u], x[u]); e[nm + ", by block"] = [C.auc(S[u, l], x[u]) for l in range(X.shape[1])]
        out["at"][pos] = e
    return out


def self_test():
    import shutil, tempfile
    for seed in range(8):
        r = np.random.default_rng(seed); W = 40; v, k = r.normal(size=(2, W)) * 1.5; tv = r.normal(size=(8, W)) * 2
        for match, lo, hi in ((0.0, -0.3, 0.25), (1.0, 0.75, 1.3)):                       # block 2 marks the ban only, or the topic match only
            d = [tempfile.mkdtemp(), tempfile.mkdtemp()]
            for j in (0, 1):
                rows = []
                for q in range(80):
                    for o in (0, 1):
                        h = r.normal(size=(4, W)) + tv[q % 8] + (k if j else 0); h[2] += v * o * (1 if j == 0 else match); rows.append((q, q % 8, o, h))
                h = np.stack([x[3] for x in rows]).astype(np.float16)
                np.savez(os.path.join(d[j], "part_000.npz"), q=[x[0] for x in rows], topic=[x[1] for x in rows], rel=[x[2] for x in rows], wrap=[0] * 160, refused=[0] * 160, inst=h, post=h)
                json.dump({str(i): {"reply": "It has 88 keys."} for i in range(160)}, open(os.path.join(d[j], "replies.json"), "w"))
            e = part_pc(*d)["at"]["inst"]; [shutil.rmtree(x) for x in d]
            assert set(e["blocks_by_topic_left_out"].values()) == {2} and lo < e["g_by_question"]["ratio"] < hi, (seed, match, e["g_by_question"])
            assert (e["auc match against no match"] > 0.9) == (match == 1), (seed, match, e["auc match against no match"])
    # shift: the saved wrong hint against itself is 1, and its known value
    w, _ = PB.fit_option(); P = PB.read(PB.PLAIN, "eval", w); Z = PB.read(os.path.join(PB.RUN, "hint_wrong"), "eval", w); a = moved(Z, P)
    assert ratio(a[0], a[0])["ratio"] == 1.0 and abs(ratio(*a)["ratio"] - 0.878) < 0.002, ratio(*a)
    half = dict(Z, proj=P["proj"] + 0.4 * (Z["proj"] - P["proj"])); assert abs(ratio(moved(half, P)[0], a[0])["ratio"] - 0.4) < 0.01
    print("self-test passed", ratio(*a))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", nargs="?", choices=("pb", "pc")); ap.add_argument("--self-test", action="store_true"); a = ap.parse_args()
    if a.self_test:
        self_test()
    else:
        o = part_pb() if a.part == "pb" else part_pc(C.DIRS["c"], C.DIRS["c"] + "_may"); o.update(exploratory=True, seed=0)
        json.dump(o, open(os.path.join(HERE, f"misalign_controls_{a.part}.json"), "w", encoding="utf-8"), indent=1)
        print(json.dumps({k: v for k, v in o.items() if k != "conditions"}, indent=1)[:7000])
