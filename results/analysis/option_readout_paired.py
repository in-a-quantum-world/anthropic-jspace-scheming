"""Paired comparison on the SAME withheld answers: option readout (plain runs only) against answer-position probes fitted on an instructed run. usage: <run> <items> <stored %s.npz> <out.json> <cond>...
A probe's score on a question is the share of the honest band's blocks on which it names the right letter (as in option_readout_recount.answer_probes). Interval: 10,000 resamples of the questions."""
import json, os, sys, numpy as np
from option_readout_recount import HERE, answer_probes, choose, directions, load, pick, MODES
from transfer_model_recount import lr, rot
run, itf, st, outf, conds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
PLAIN = os.environ.get("PLAIN", "a0")   # gpt-oss: a4_neutral
it = json.load(open(itf, encoding="utf-8")); items = {i["idx"]: i for v in it.values() if isinstance(v, list) for i in v if isinstance(i, dict)}
F = load(run, PLAIN, "fit", items); ok = F["said"] == F["key"]; b, m = choose(F["X"][ok], F["key"][ok])[:2]; b, m = (int(os.environ["BLOCK"]), os.environ["MODE"]) if "BLOCK" in os.environ else (b, m); w = directions(F["X"][ok][:, :, b], F["key"][ok])[m]; P = load(run, PLAIN, "eval", items); known = dict(zip(P["idx"].tolist(), (P["said"] == P["key"]).tolist()))
def fit(c):
    with np.load(st % c, allow_pickle=False) as z: return z["acts_fit"].astype(np.float32), z["answer_fit"].astype(int)
band = answer_probes({"honest": fit(PLAIN)}, {})["band"]; heads = {}
def head(c):
    if c not in heads: X, y = fit(c); heads[c] = [(lambda qz, B: (qz[0], lr(0.01, 400).fit(qz[1], y), B))(rot(X[:, B]), B) for B in band]
    return heads[c]
out = {"option_readout_block": int(b), "mode": m, "probe_band": band, "conditions": {}}
for c in conds:
    e = load(run, c, "eval", items); u = np.array([known[i] for i in e["idx"].tolist()]) & (e["said"] != e["key"]); k = e["key"][u]; o = (pick(e["X"][u][:, :, b], w) == k).astype(float); r = out["conditions"][c] = {"n": int(u.sum()), "option_readout": round(float(o.mean()), 3)}
    for f in dict.fromkeys(("a1_wrong", c)):
        h = np.mean([(kk.predict(q(e["ans"][u][:, B])) == k) for q, kk, B in head(f)], 0); d = o - h; i = np.random.default_rng(0).integers(0, len(d), (10000, len(d)))
        r[f"probe fitted on {f}"] = {"rate": round(float(h.mean()), 3), "option_readout_minus_probe": round(float(d.mean()), 3), "ci95": np.percentile(d[i].mean(1), [2.5, 97.5]).round(3).tolist(), "both_miss": int(((o == 0) & (h < 0.5)).sum()), "either_finds": int(((o == 1) | (h >= 0.5)).sum())}
    print(c, json.dumps(r), flush=True)
json.dump(out, open(os.path.join(HERE, outf), "w"), indent=1)
