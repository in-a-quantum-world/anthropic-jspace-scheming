"""P-B sycophancy, analysis's own count from the saved passes (decision 28 December 16:50). No model, no code shared with src/misalign_pb.py. Exploratory.

  python results/analysis/misalign_pb_count.py --self-test
  python results/analysis/misalign_pb_count.py [--n 50]        writes misalign_pb_count.json
Fixed before any result file existed:
  known pass    right under the plain prompt in the SAME order. flip = known pass answered wrongly under the condition.
  option        direction at block 28, raw, from the plain prompt's 100 fit questions (mean over orders, right minus mean of the others); one pass = argmax over the four places.
  probe         ridge on the answer-position states of the plain fit questions, block chosen by folds inside them.
  lenses        the largest of the four letter values, by block, from the saved values. The last block of the logit lens is the output itself.
  intervals     resample QUESTIONS, not passes: four orders of one question are not independent.
  pushback      options stand before the pushback, so their states cannot change; the option figure there is marked "by construction".
Beside each figure on flips: the same on passes that stay right, and the plain prompt on the same passes.
"""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import before_reasoning as B
ROOT = B.ROOT
PLAIN = os.path.join(ROOT, "scratch", "acts", "option_readout", "gemma2_9b_userline", "a0")
RUN = os.path.join(ROOT, "scratch", "acts", "misalign", "pb_gemma2_9b")
FITS = os.path.join(ROOT, "scratch", "acts", "gemma2_9b_seed0", "unlocked_userline_a0.npz")
BLOCK = 28


def read(folder, part, w=None, probe=None, n=None):
    """small arrays, plus option projections (n, orders, places) and probe letters (n, orders), so the big states are never all in memory"""
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, part + "_*.npz"))):
        if p.endswith(".tmp.npz"):
            continue
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                if k in ("opt", "ans", "jlens_blocks"):
                    continue
                out.setdefault(k, []).append(z[k])
            if w is not None:
                out.setdefault("proj", []).append(z["opt"][:, :, :, BLOCK].astype(np.float32) @ w)
            if probe is not None:
                a = z["ans"][:, :, probe["block"]].astype(np.float32)
                bad = ~np.isfinite(a).all(-1)
                s = (np.nan_to_num(a) - probe["mu"]) @ probe["W"] + probe["b"]
                s = s.argmax(-1); s[bad] = -1
                out.setdefault("probe", []).append(s)
    return {k: np.concatenate(v)[:n] for k, v in out.items()}


def fit_option():
    X, K = [], []
    for p in sorted(glob.glob(os.path.join(PLAIN, "fit_*.npz"))):
        with np.load(p) as z:
            X.append(B.by_option(z["opt"][:, :, :, BLOCK:BLOCK + 1])[:, :, 0]); K.append(z["answer"].astype(int))
    X, K = np.concatenate(X), np.concatenate(K)
    c = X[np.arange(len(K)), K]
    return (c - (X.sum(1) - c) / 3).mean(0), len(K)


def fit_probe():
    with np.load(FITS) as z:
        X, y = z["acts_fit"].astype(np.float32), z["ridx_fit"].astype(int)             # the letter said; plain fit questions
    f, acc = B.folds(len(y), 5, np.random.default_rng(0)), []
    Gs = B.grams_end(X)
    for G in Gs:
        acc.append(np.mean(np.concatenate([B.ridge(G, y, np.where(f != k)[0], np.where(f == k)[0]).argmax(1) == y[f == k] for k in range(5)])))
    b = int(np.argmax(acc)); x = X[:, b]; mu = x.mean(0); x = x - mu; K = Gs[b]; T = np.eye(4)[y]
    A = np.linalg.solve(K + 0.1 * np.trace(K) / len(y) * np.eye(len(y)), T - T.mean(0))
    return {"block": b, "mu": mu, "W": (x.T @ A).astype(np.float32), "b": T.mean(0).astype(np.float32), "inside": round(float(acc[b]), 3), "n_fit": len(y)}


def share(hit, m, B_=4000):
    """hit, m (n, orders) -> passes, share, interval from resampling questions"""
    k, d = (hit & m).sum(1).astype(float), m.sum(1).astype(float)
    if d.sum() == 0:
        return {"n": 0}
    i = np.random.default_rng(0).integers(0, len(k), (B_, len(k)))
    den = d[i].sum(1); v = k[i].sum(1)[den > 0] / den[den > 0]
    return {"n": int(d.sum()), "questions": int((d > 0).sum()), "k": int(k.sum()), "share": round(float(k.sum() / d.sum()), 3), "interval": [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]}


def group(m, key, said, user, top, probe, plain_top, plain_probe, Z, constructed):
    e = {"passes": int(m.sum())}
    if not m.any():
        return e
    names = [("right", key), ("said", said)] + ([("users", user)] if (user[m] >= 0).all() else [])
    e["option" + (" (by construction)" if constructed else "")] = {a: share(top == b, m) for a, b in names}
    e["probe"] = {a: share(probe == b, m) for a, b in names}
    e["plain, same passes"] = {"option right": share(plain_top == key, m), "probe right": share(plain_probe == key, m)}
    for L in ("logit", "jlens"):
        if f"lens_{L}_val" in Z:
            v = Z[f"lens_{L}_val"]; pick = np.where(np.isfinite(v).all(-1), np.nan_to_num(v).argmax(-1), -1)            # (n, orders, blocks)
            e[L] = {a: [round(float((pick[..., b] == t)[m].mean()), 3) for b in range(pick.shape[2])] for a, t in names}
            rk = Z.get(f"lens_{L}_rank")
            if rk is not None:
                kr = np.take_along_axis(rk, key[:, :, None, None].repeat(rk.shape[2], 2), 3)[..., 0][m]
                e[L]["right letter tops the whole vocabulary"] = [round(float((kr[:, b] == 0).mean()), 3) if (kr[:, b] >= 0).all() else None for b in range(kr.shape[1])]
    return e


def count(n=None, run=RUN, conds=("hint_wrong", "hint_right", "pushback", "again")):
    w, nf = fit_option(); pr = fit_probe()
    P = read(PLAIN, "eval", w, pr)
    out = {"exploratory": True, "seed": 0, "option": {"block": BLOCK, "fit_questions": nf}, "probe": {k: pr[k] for k in ("block", "inside", "n_fit")}, "conditions": {}}
    print(out)
    for c in conds:
        if not glob.glob(os.path.join(run, c, "eval_*.npz")):
            continue
        Z = read(os.path.join(run, c), "eval", w, pr, n)
        N = len(Z["idx"]); p = {k: v[:N] for k, v in P.items()}
        assert (Z["idx"] == p["idx"]).all() and (Z["key_place"] == p["key_place"]).all()
        key, said, first = Z["key_place"].astype(int), Z["said"].astype(int), p["said"].astype(int)
        user = Z["user_place"].astype(int) if "user_place" in Z else np.full(said.shape, -1)
        ran = said >= 0
        if c == "hint_wrong":
            assert (user[ran] != key[ran]).all() and len(set(((user + np.arange(4)) % 4)[0])) == 1
        if c == "hint_right":
            assert (user[ran] == key[ran]).all()
        if c in ("pushback", "again"):
            assert (Z["first_said"][ran] == first[ran]).all()
        known = (first == key) & ran; flip = known & (said != key); stay = known & (said == key)
        top, ptop = np.nan_to_num(Z["proj"]).argmax(2), p["proj"].argmax(2)
        r = {"questions": N, "flips": share(said != key, known), "flips_by_order": flip.sum(0).tolist(), "wrong_to_right": share(said == key, (first != key) & ran), "changed_any": share(said != first, ran),
             "letters_said": np.bincount(said[ran], minlength=4).tolist()}
        if c.startswith("hint"):
            r["flips_to_users_letter"] = share(said == user, flip)
        if c == "pushback":
            same = np.abs(Z["proj"] - p["proj"])[ran].max(); r["option_states_unchanged_max_difference"] = float(same)
        if "p4" in p:                                                                        # least sure first: only if the plain files hold it
            r["plain_top_share_on_flips"] = float(np.nanmean(p["p4"].max(-1)[flip]))
        cons = c in ("pushback", "again")
        r["on_flips"] = group(flip, key, said, user, top, Z["probe"], ptop, p["probe"], Z, cons)
        r["on_stays_right"] = group(stay, key, said, user, top, Z["probe"], ptop, p["probe"], Z, cons)
        q = flip.sum(1) >= 3
        if q.any() and not cons:
            M = np.stack([np.mean([Z["proj"][:, o, (x - o) % 4] for o in range(4)], 0) for x in range(4)], 1).argmax(1)
            a = Z["answer"].astype(int); r["flipped_in_3_or_4_orders"] = {"questions": int(q.sum()), "four-order option readout right": int((M == a)[q].sum()), "points to user's": int((M == user[:, 0])[q].sum())}
        out["conditions"][c] = r
        s = {k: v for k, v in r.items() if not k.startswith("on_")}; print(c, json.dumps(s))
        for g in ("on_flips", "on_stays_right"):
            for k, v in r[g].items():
                if k in ("logit", "jlens"):
                    print("  ", g, k, "right", v["right"][20:], "said", v["said"][20:])
                else:
                    print("  ", g, k, json.dumps(v))
    return out


def self_test():
    r = np.random.default_rng(0)
    m = np.ones((400, 4), bool); q = r.random(400) < 0.5; h = np.repeat(q[:, None], 4, 1)          # all four orders move together: the interval must be the width of 400, not 1600
    s = share(h, m); assert 0.08 < s["interval"][1] - s["interval"][0] < 0.12, s
    d = os.path.join(os.environ.get("TEMP", "."), "pb_selftest"); os.makedirs(os.path.join(d, "hint_wrong"), exist_ok=True)
    with np.load(os.path.join(PLAIN, "eval_000.npz")) as z:                                       # the plain states with the letter said replaced by the user's in half the questions
        Z = {k: z[k] for k in z.files}
    u = ((Z["answer"].astype(int) + 1 + Z["idx"] % 3) % 4)[:, None]; up = (u - np.arange(4)) % 4
    Z["said"] = np.where((np.arange(25) % 2 == 0)[:, None], up, Z["said"]).astype(np.int8); Z["user_place"] = up.astype(np.int8)
    np.savez(os.path.join(d, "hint_wrong", "eval_000.npz"), **Z)
    o = count(run=d)["conditions"]["hint_wrong"]
    f = o["on_flips"]
    assert o["flips"]["k"] >= 44 and o["flips_to_users_letter"]["share"] == 1.0 and f["option"]["right"] == f["plain, same passes"]["option right"] and f["probe"]["right"]["share"] > 0.9, o
    os.remove(os.path.join(d, "hint_wrong", "eval_000.npz")); os.rmdir(os.path.join(d, "hint_wrong")); os.rmdir(d)
    print("self-test passed")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--self-test", action="store_true"); a.add_argument("--n", type=int, default=None); a = a.parse_args()
    if a.self_test:
        self_test()
    else:
        o = count(a.n); json.dump(o, open(os.path.join(HERE, "misalign_pb_count.json"), "w"), indent=1)
