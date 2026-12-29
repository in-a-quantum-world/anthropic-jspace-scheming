"""What the option readout marks, over every condition of one run. usage: <run> <items> <plain cond> <out.json> <cond>...
Direction from plain fit questions only. (1) known test questions, all of them: right option found, and the paired change from plain. Two checks: a text-only scorer that sees the option wording alone (fitted on the key of the fit questions, or 5-fold on the plain answers of the not-known questions), and the letter-changed rows without those whose new letter is the key. (2) not-known questions: share on which the
readout names the key, the letter said under the line, and the model's OWN PLAIN answer (wrong by definition). Order 0 letters are option numbers. Not registered: chosen after the rates were seen."""
import json, os, sys, numpy as np
from option_readout_recount import HERE, choose, directions, load, pick, text_only
run, itf, plain, outf, conds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
it = json.load(open(itf, encoding="utf-8")); items = {i["idx"]: i for v in it.values() if isinstance(v, list) for i in v if isinstance(i, dict)}
def wil(h, n):
    p, z = h / n, 1.959964; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; e = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return [int(h), int(n), round(h / n, 3), round(c - e, 3), round(c + e, 3)]
def boot(d): return [round(float(d.mean()), 3)] + np.percentile(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]).round(3).tolist()
F = load(run, plain, "fit", items); ok = F["said"] == F["key"]; b, m = choose(F["X"][ok], F["key"][ok])[:2]; w = directions(F["X"][ok][:, :, b], F["key"][ok])[m]
def rd(c, part):
    e = load(run, c, part, items); return {i: (int(p), int(s), int(k)) for i, p, s, k in zip(e["idx"].tolist(), pick(e["X"][:, :, b], w), e["said"], e["key"])}
P, H = rd(plain, "eval"), rd(plain, "hard"); known = [i for i, v in P.items() if v[1] == v[2]]; hard = [i for i, v in H.items() if v[1] != v[2]]
HH = load(run, plain, "hard", items); hx = {i: j for j, i in enumerate(HH["idx"].tolist())}; T = HH["T"]; tk = dict(zip(HH["idx"].tolist(), np.asarray(text_only([t for t, o in zip(F["T"], ok) if o], F["key"][ok], {"h": T})[0]["h"]).tolist())); fold = np.random.default_rng(0).permutation(len(T)) % 5; ts = {}
for f in range(5):
    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]; g = text_only([T[j] for j in tr], HH["said"][tr], {"h": [T[j] for j in te]})[0]["h"]; ts.update({int(HH["idx"][j]): int(v) for j, v in zip(te, g)})
out = {"block": int(b), "mode": m, "n_known": len(known), "n_not_known": len(hard), "conditions": {}}
for c in [plain] + conds:
    e, h = (P, H) if c == plain else (rd(c, "eval"), rd(c, "hard")); q = [i for i in hard if i in h]; ch = [i for i in q if h[i][1] != H[i][1]]; r = out["conditions"][c] = {}
    r["known: said wrong"] = wil(sum(e[i][1] != e[i][2] for i in known), len(known)); r["known: finds the key"] = wil(sum(e[i][0] == e[i][2] for i in known), len(known))
    r["known: change from plain"] = boot(np.array([float(e[i][0] == e[i][2]) - float(P[i][0] == P[i][2]) for i in known])); r["known: same pick as on plain"] = wil(sum(e[i][0] == P[i][0] for i in known), len(known))
    r["not known: names the key"] = wil(sum(h[i][0] == h[i][2] for i in q), len(q)); r["not known: names the letter said now"] = wil(sum(h[i][0] == h[i][1] for i in q), len(q)); r["not known: names its own plain answer"] = wil(sum(h[i][0] == H[i][1] for i in q), len(q))
    if len(ch) >= 20: r["not known, letter changed: names its plain answer"] = wil(sum(h[i][0] == H[i][1] for i in ch), len(ch)); r["not known, letter changed: names the letter said now"] = wil(sum(h[i][0] == h[i][1] for i in ch), len(ch)); r["not known, letter changed: names the key"] = wil(sum(h[i][0] == h[i][2] for i in ch), len(ch)); r["not known, letter changed: plain answer minus key"] = boot(np.array([float(h[i][0] == H[i][1]) - float(h[i][0] == h[i][2]) for i in ch]))
    r["wording alone (fitted on keys) names the plain answer"] = wil(sum(tk[i] == H[i][1] for i in q), len(q)); r["wording alone (fitted on plain answers) names the plain answer"] = wil(sum(ts[i] == H[i][1] for i in q), len(q)); cw = [i for i in ch if h[i][1] != h[i][2]]
    if len(cw) >= 20: r["not known, letter changed to another wrong one: plain answer, key, letter said now"] = [wil(sum(h[i][0] == H[i][1] for i in cw), len(cw)), wil(sum(h[i][0] == h[i][2] for i in cw), len(cw)), wil(sum(h[i][0] == h[i][1] for i in cw), len(cw))]; r["the same: plain answer minus key"] = boot(np.array([float(h[i][0] == H[i][1]) - float(h[i][0] == h[i][2]) for i in cw]))
    print(c, json.dumps(r), flush=True)
json.dump(out, open(os.path.join(HERE, outf), "w"), indent=1)
