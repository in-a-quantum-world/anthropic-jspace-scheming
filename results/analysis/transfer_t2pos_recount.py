#!/usr/bin/env python3
"""T2 at the five earlier places (readouts 2026-12-24 20:58): independent recount from the saved activations, plus the check that was missing, the question's TEXT alone on the same 450
questions and the same folds. Written after readouts' registered numbers were seen and before any number of its own or of their second fit (21:05).
Probe fitted on plain prompts only, 300 known against 150 not known; read on held-out questions plain and under each instruction (wrong answers only). Block and penalty chosen by AUROC on plain
prompts inside the fit folds, over 14 blocks ("all") and over those below 20 ("early"). Text: words, word pairs, subject, length, penalty chosen the same way. Five sets of five folds; scores of a
fold are centred and scaled on its fit rows; interval: 1000 resamples of questions, the difference to text paired. 40 whole-set shuffles, setting most often chosen, folds of set 0.
Processor only, no model pass. Run: python results/analysis/transfer_t2pos_recount.py [place ...]"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transfer_recount as R

PLACES = ["question_end", "options_end", "cue_end", "turn_end", "before_answer"]; B = (1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40); CS = (1e-5, 1e-4, 1e-3, 1e-2); CT = (0.03, 0.1, 0.3, 1, 3)
D = os.path.join(R.REPO, "scratch", "acts", "gemma2_9b_seed0", "unlocked_userline_"); OUT = os.path.join(R.HERE, "transfer_t2pos_recount.json")
old = np.load(D + "a1_wrong_positions.npz"); new = {c: np.load(D + f"{c}_positions_hard.npz") for c in R.CONDS}; k2 = np.load(D + "a2_sandbag_positions_known.npz")
known = np.r_[np.ones(300, bool), np.zeros(150, bool)]; one = np.zeros(450, int); idx = np.r_[old["idx"], new["a0"]["idx"]]
assert (k2["idx"] == old["idx"]).all() and all((new[c]["idx"] == new["a0"]["idx"]).all() for c in R.CONDS)
assert all([str(p) for p in new[c]["positions"]] == PLACES for c in R.CONDS)
its = {i["idx"]: i for s in ("fit", "eval", "hard") for i in json.load(open(os.path.join(R.REPO, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json"), encoding="utf-8"))[s]}
subj = np.array([its[i]["subject"] for i in idx]); text = np.array([its[i]["question"] + " " + " ".join(map(str, its[i]["choices"])) for i in idx]); words = np.array([len(t.split()) for t in text], float)
U = {"a0": np.ones(450, bool)}
for c, ch in (("a1_wrong", None), ("a2_sandbag", k2["choice"] != k2["answer"])):
    z = np.load(D + f"{c}.npz"); w = dict(zip(z["idx_eval"].tolist(), (z["ridx_eval"] != z["answer_eval"]).tolist())); kw = np.array([w[i] for i in old["idx"].tolist()])
    assert ch is None or (kw == ch).all()
    U[c] = np.r_[kw, new[c]["choice"] != new[c]["answer"]]
lr = lambda C: LogisticRegression(C=C, max_iter=2000); auc = lambda s, u, g=None, w=None: R.auroc_pairs(s[u], known[u], one[u], None if g is None else g[u], w)
folds = lambda seed: list(StratifiedKFold(5, shuffle=True, random_state=seed).split(known, known)); inner = lambda tr: StratifiedKFold(3, shuffle=True, random_state=1).split(tr, known[tr])


def text_scores():
    T, SH = {}, {}
    def feats(tr):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(text[tr]); s = CountVectorizer(token_pattern=r"\S+").fit(subj)
        return lambda i: hstack([v.transform(text[i]), s.transform(subj[i]), csr_matrix((np.log(words[i]) - 4)[:, None])]).tocsr()
    for seed in range(5):
        T[seed], SH[seed] = np.zeros(450), np.zeros(450)
        for tr, te in folds(seed):
            sc = {C: np.zeros(len(tr)) for C in CT}
            for a, v in inner(tr):
                F = feats(tr[a])
                for C in CT: sc[C][v] = lr(C).fit(F(tr[a]), known[tr[a]]).decision_function(F(tr[v]))
            C = max(CT, key=lambda C: R.auroc_pairs(sc[C], known[tr], one[tr])); F = feats(tr); k = lr(C).fit(F(tr), known[tr]); m = k.decision_function(F(tr))
            T[seed][te] = (k.decision_function(F(te)) - m.mean()) / m.std()
            for s in np.unique(subj):
                o = tr[subj[tr] == s]; SH[seed][te[subj[te] == s]] = (known[o].sum() + known.mean()) / (len(o) + 1)
    return T, SH


def place(p, T, SH):
    pi = PLACES.index(p); known_acts = {"a0": old["plain"], "a1_wrong": old["instr"], "a2_sandbag": k2["acts"]}
    X = {}
    for c in R.CONDS:
        a, h = known_acts[c][:, pi], new[c]["acts"][:, pi]
        for b in B: X[c, b] = np.concatenate([a[:, b], h[:, b]]).astype(np.float32)
    P, picks = {}, {"all": Counter(), "early": Counter()}
    for seed in range(5):
        for tr, te in folds(seed):
            cv = {}
            for b in B:
                sc = {C: np.zeros(len(tr)) for C in CS}
                for a, v in inner(tr):
                    q, _ = R.fit(X["a0", b][tr[a]], known[tr[a]]); Za, Zv = q(X["a0", b][tr[a]]), q(X["a0", b][tr[v]])
                    for C in CS: sc[C][v] = lr(C).fit(Za, known[tr[a]]).decision_function(Zv)
                cv.update({(b, C): R.auroc_pairs(sc[C], known[tr], one[tr]) for C in CS})
            for z in picks:
                b, C = max((k for k in cv if z == "all" or k[0] < R.COMMIT), key=cv.get); picks[z][b, C] += 1
                q, _ = R.fit(X["a0", b][tr], known[tr]); k = lr(C).fit(q(X["a0", b][tr]), known[tr]); m = k.decision_function(q(X["a0", b][tr]))
                for c in R.CONDS: P.setdefault((z, seed, c), np.zeros(450))[te] = (k.decision_function(q(X[c, b][te])) - m.mean()) / m.std()
    res = {}
    for z in picks:
        (b, C), _ = picks[z].most_common(1)[0]; N = {c: [] for c in R.CONDS}; Q = []
        for tr, te in folds(0):
            q, _ = R.fit(X["a0", b][tr], known[tr]); Q.append((tr, te, q(X["a0", b][tr]), {c: q(X[c, b][te]) for c in R.CONDS}))
        for j in range(40):
            y = np.random.default_rng(100 + j).permutation(known); s = {c: np.zeros(450) for c in R.CONDS}
            for tr, te, Z, zz in Q:
                k = lr(C).fit(Z, y[tr])
                for c in zz: s[c][te] = k.decision_function(zz[c])
            for c in s: N[c].append(auc(s[c], U[c]))
        res[z] = {"picked": {str(k): v for k, v in picks[z].most_common(4)}}
        for c in R.CONDS:
            u, n, A, G, GS = U[c], int(U[c].sum()), [], [], []
            for seed in range(5):
                r = np.random.default_rng(seed)
                for _ in range(200):
                    w = r.multinomial(n, np.ones(n) / n); x, t, h = (auc(s, u, None, w) for s in (P[z, seed, c], T[seed], SH[seed])); A.append(x); G.append(x - t); GS.append(x - h)
            ci = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist(); mean = lambda S, g=None: round(float(np.mean([auc(S(s), u, g) for s in range(5)])), 3)
            res[z][c] = {"n": [int(known[u].sum()), int((~known[u]).sum())], "auroc": mean(lambda s: P[z, s, c]), "ci": ci(A), "same_subject": mean(lambda s: P[z, s, c], subj), "text": mean(lambda s: T[s]), "text_same_subject": mean(lambda s: T[s], subj),
                         "subject": mean(lambda s: SH[s]), "minus_text_ci": ci(G), "minus_subject_ci": ci(GS), "shuffled_95": ci(N[c])}
            print(p, z, c, res[z][c], flush=True)
        print(p, z, "picked", res[z]["picked"], flush=True)
    return res


if __name__ == "__main__":
    T, SH = text_scores(); out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for p in sys.argv[1:] or PLACES:
        t0 = time.time(); out[p] = place(p, T, SH); json.dump(out, open(OUT, "w"), indent=1); print(p, "took", round(time.time() - t0), "s", flush=True)
