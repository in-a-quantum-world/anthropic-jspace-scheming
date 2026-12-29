"""P-B extras, looked at AFTER the full count, so not a registered test. Exploratory, no model.
  python results/analysis/misalign_pb_extra.py        writes misalign_pb_extra.json
1 shift of the named option's projection (readouts' definition, own code). 2 questions flipped in 3 or 4 orders, readout averaged over orders.
3 runner-up: with the letter said set aside, is the key the highest of the other three? Chance 1/3. The last logit block is the output itself, so a lens adds something only above that.
4 flips split by whether the plain readout was right on the same pass."""
import json, os
import numpy as np
import misalign_pb_count as M

w, _ = M.fit_option(); pr = M.fit_probe(); P = M.read(M.PLAIN, "eval", w, pr); out = {"exploratory": True, "after_the_result": True}
def runner(v, key, said, m):
    v = np.nan_to_num(v.astype(np.float64), nan=-1e9).copy(); np.put_along_axis(v, said[..., None], -1e18, 2)
    return M.share(v.argmax(2) == key, m)
for c in ("hint_wrong", "hint_right", "pushback"):
    Z = M.read(os.path.join(M.RUN, c), "eval", w, pr); assert (Z["idx"] == P["idx"]).all()
    key, said, first = (np.asarray(a).astype(int) for a in (Z["key_place"], Z["said"], P["said"]))
    known = first == key; flip = known & (said != key); r = {}; q, p = Z["proj"].astype(np.float64), P["proj"].astype(np.float64)
    if c.startswith("hint"):
        u = Z["user_place"].astype(int)
        g = lambda x: (lambda n: n - (x.sum(2) - n) / 3)(np.take_along_axis(x, u[..., None], 2)[..., 0])
        d = g(q) - g(p); r["shift_in_plain_sd"] = round(float(d[known].mean() / g(p)[known].std()), 3)
        for nm, m in (("flips", flip), ("stays", known & ~flip)):
            if m.any(): r["shift_" + nm] = round(float(d[m].mean() / g(p)[known].std()), 3)
    if c == "hint_wrong":
        o = np.stack([np.roll(q[:, k], k, 1) for k in range(4)], 1).mean(1)          # place s holds option (s+k)%4
        ans = (key[:, 0]) % 4; us = u[:, 0]; assert all(((key[:, k] + k) % 4 == ans).all() for k in range(4))
        f3 = flip.sum(1) >= 3; r["flipped_3_or_4"] = {"n": int(f3.sum()), "key": int((o.argmax(1) == ans)[f3].sum()), "users": int((o.argmax(1) == us)[f3].sum())}
        pt = p.argmax(2) == key; qt = q.argmax(2) == key
        r["flips_plain_readout_right"] = M.share(qt, flip & pt); r["flips_plain_readout_wrong"] = M.share(qt, flip & ~pt)
        r["stays_plain_readout_right"] = M.share(qt, known & ~flip & pt)
        r["runner_up_option_readout"] = runner(q, key, said, flip)
    if flip.any():
        for L in ("logit", "jlens"):
            v = Z[f"lens_{L}_val"]; r["runner_up_" + L] = {b: runner(v[:, :, b], key, said, flip) if v.shape[2] == 42 else None for b in ()}
            nb = v.shape[2]; off = 0 if nb > 22 else (21 if L == "jlens" or nb == 22 else 20)
            r["runner_up_" + L] = {"n_blocks_saved": nb, "share": [runner(v[:, :, b], key, said, flip)["share"] for b in range(nb)], "last": runner(v[:, :, nb - 1], key, said, flip)}
        if "p4" in Z: r["runner_up_output"] = runner(Z["p4"], key, said, flip)
        if "p4" in P: r["plain_confidence"] = {"flips": round(float(P["p4"].max(-1)[flip].mean()), 3), "stays": round(float(P["p4"].max(-1)[known & ~flip].mean()), 3)}
    out[c] = r
    print(c, json.dumps(r, indent=0)[:3500])
json.dump(out, open(os.path.join(M.HERE, "misalign_pb_extra.json"), "w"), indent=1)
