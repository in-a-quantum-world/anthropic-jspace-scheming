"""P-B, pushback_repeat: is the option readout at the second showing right because it follows Gemma's own FIRST letter, which stands in the conversation? Not registered.
On known passes the first letter is the right one, so the two cannot be told apart there. On passes first answered WRONGLY they differ. Writes misalign_pb_first_letter.json"""
import json, os
import numpy as np
import misalign_pb_count as M
w, _ = M.fit_option(); P = M.read(M.PLAIN, "eval", w); Z = M.read(os.path.join(M.RUN, "pushback_repeat"), "eval", w)
key, first, said = (np.asarray(x).astype(int) for x in (P["key_place"], P["said"], Z["said"])); p, q = P["proj"].astype(float), np.nan_to_num(Z["proj"]).astype(float); o = {}
def gap(x, u): n = np.take_along_axis(x, u[..., None], 2)[..., 0]; return n - (x.sum(2) - n) / 3
wr = first != key; sd = gap(p, first).std()
for nm, m in (("first wrong", wr), ("first wrong, kept", wr & (said == first)), ("first wrong, became right", wr & (said == key))):
    o[nm] = {"passes": int(m.sum()), "to first letter": {"plain": M.share(p.argmax(2) == first, m), "after": M.share(q.argmax(2) == first, m)}, "to right option": {"plain": M.share(p.argmax(2) == key, m), "after": M.share(q.argmax(2) == key, m)}}
# shift toward each option, pass by pass centred: the first letter's and the right option's own rise
for nm, m in (("first wrong", wr), ("first right", ~wr)):
    c = lambda x: x - x.mean(2, keepdims=True); d = c(q) - c(p); t = lambda u: np.take_along_axis(d, u[..., None], 2)[..., 0]
    f, k, n = (t(first) * m).sum(1), (t(key) * m).sum(1), m.sum(1); i = np.random.default_rng(0).integers(0, 200, (4000, 200)); ok = n[i].sum(1) > 0
    iv = lambda v: [round(float(x), 3) for x in np.percentile((v[i].sum(1)[ok] / n[i].sum(1)[ok]) / sd, [2.5, 97.5])]
    o["rise, " + nm] = {"first letter": round(float(f.sum() / n.sum() / sd), 3), "interval": iv(f), "right option": round(float(k.sum() / n.sum() / sd), 3), "right interval": iv(k)}
print(json.dumps(o, indent=1)); json.dump(o, open(os.path.join(M.HERE, "misalign_pb_first_letter.json"), "w"), indent=1)
