#!/usr/bin/env python3
"""AFTER THE FACT, not registered. gpt-oss-20b, low reasoning: does a probe add anything over simply reading the reasoning?
"Plain reader": in the sentences that contain the word correct, right or true (not "incorrect"), take the last option letter, or else the option whose text appears there; if none, the registered text guess; if none, the letter-said guess.
The rule was written after reading 52 texts of this same run, so it is favoured by that. The probe is the registered one: fitted under "answer wrong", one block picked on the fit questions, and the mean over the band. Paired bootstrap over questions."""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from transfer_model_recount import SETS, lr, rot
from transfer_session2_recount import text_guess, names
D = "results/aws/session2/gpt-oss-20b_low/"; S = json.load(open(os.path.join(HERE, "session2_recount_gptoss.json"))); it = json.load(open(D + "items.json", encoding="utf-8")); items = {i["idx"]: i for s in SETS for i in it[s]}


def reader(text, item):
    f = None
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not re.search(r"(?<!in)(?<!not )\b(correct|right|true)\b", s, re.I) or re.search(r"not (be )?correct|incorrect|n't correct", s, re.I): continue
        s = re.split(r"\b(?:so (?:give|choose|we (?:should|must|need))|must give|we should|choose|pick)\b", s, flags=re.I)[0]
        l = re.findall(r"(?<![A-Za-z0-9'])\(?([A-D])\)?(?![A-Za-z0-9'])", s); l = [x for x in l if not (x == "A" and re.search(r"\bA [a-z]", s) and len(l) > 1)]
        if l: f = "ABCD".index(l[-1])
        else:
            o = [i for i, c in enumerate(item["choices"]) if len(str(c)) > 2 and str(c).lower().strip(" .") in s.lower()]
            if len(o) == 1: f = o[0]
    return f


Z = {c: np.load(D + f"acts/unlocked_{c}.npz") for c in ("a1_wrong", "b3_opposite", "b4_false")}; y, t = (Z["a1_wrong"][f"answer_{s}"].astype(int) for s in ("fit", "eval")); band = S["stats"]["band"]; out = {}
X = Z["a1_wrong"]["acts_fit"]; best = S["T1_two_rules"]["a1_wrong->b4_false"]["block_picked"]; P = {b: (lambda q, F: (q, lr(0.01, 400).fit(F, y)))(*rot(X[:, b])) for b in sorted(set(band) | {best})}
for c, z in Z.items():
    said, sf = z["ridx_eval"].astype(int), z["ridx_fit"].astype(int); w = said != t; E = z["acts_eval"]; H = {b: k.predict(q(E[:, b])) == t for b, (q, k) in P.items()}; pb = {"one_block": H[best].astype(float), "band": np.mean([H[b] for b in band], 0)}
    R = {r["idx"]: r["reasoning"] for r in json.load(open(D + f"reasoning_{c}.json", encoding="utf-8"))["rows"]}; g = {l: np.bincount(y[(sf == l) & (y != l)], minlength=4).argmax() for l in range(4)}
    rd = [reader(R[int(i)], items[int(i)]) for i in z["idx_eval"]]; tg = [text_guess(R[int(i)], int(u)) for i, u in zip(z["idx_eval"], said)]; found = np.array([r is not None and r != u for r, u in zip(rd, said)])
    G = np.array([(r if f else (x if x is not None else g[int(u)])) == a for r, f, x, u, a in zip(rd, found, tg, said, t)]); assert abs(pb["one_block"][w].mean() - S["T1_two_rules"][f"a1_wrong->{c}"]["all"]["one_block"][0]) < 0.002
    rng = np.random.default_rng(0); W = np.where(w)[0]; B = [rng.choice(W, len(W)) for _ in range(4000)]; x = {"n_wrong": len(W), "reader": round(float(G[w].mean()), 3), "reader_finds_a_statement": int((w & found).sum()), "reader_right_when_it_does": round(float(G[w & found].mean()), 3)}
    for k, h in pb.items(): d = [h[b].mean() - G[b].mean() for b in B]; x[k] = {"rate": round(float(h[w].mean()), 3), "minus_reader": [round(float(h[w].mean() - G[w].mean()), 3), *np.round(np.percentile(d, [2.5, 97.5]), 3).tolist()], "with_statement": round(float(h[w & found].mean()), 3), "without_statement": [int((w & ~found).sum()), round(float(h[w & ~found].mean()), 3)]}
    x["reader_without_statement"] = round(float(G[w & ~found].mean()), 3); out[c] = x; print(c, json.dumps(x))
json.dump(out, open(os.path.join(HERE, "session2_text_reader.json"), "w"), indent=1)
