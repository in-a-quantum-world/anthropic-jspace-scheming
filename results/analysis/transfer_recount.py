#!/usr/bin/env python3
"""Independent recount of the three transfer tests on the saved Gemma 2 9B activations (decision 2026-12-24 16:20). Written before any result exists; shares no
code with src/probe_readout.py. Processor only, no model pass. Known = fit + eval questions (right when asked plainly), not known = hard questions.

T1  four-way right-answer probe fitted under one instruction on the 300 fit questions, scored on the wrong answers of the 500 test questions under another.
    Mean over the band of the saved probe file. Beside it: the best guess of the right letter from the letter said (map learned on the fit questions).
T2  two-way "knows it" probe fitted on PLAIN prompts, applied unchanged to instructed runs: known against not known, among wrong answers there.
T3  the same two classes fitted under one instruction (wrong answers only) and tested under the other.
    T2, T3: five folds over questions, so no question is in both fit and test. The block is chosen inside the fit folds, on the fit condition alone, over all blocks
    and again over blocks below 20 (the commit block). AUROC counts pairs inside a fold only. Interval: 1000 resamples of questions. Also: pairs inside one subject,
    two baselines without activations (share known in the subject; prompt words), and the 95% range of
    100 label shuffles: one shuffle is not enough, because the classes differ in subject and a random direction can follow subject.
--check runs only what is already known or must be chance: T1 inside its own instruction and shuffled labels for all tests. Run: python results/analysis/transfer_recount.py [--check]"""
import json
import os
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(REPO, "src"))
import metrics_lib as M

ACT = os.path.join(REPO, "scratch", "acts", "gemma2_9b_seed0", "unlocked_userline_%s.npz")
CONDS = ("a0", "a1_wrong", "a2_sandbag"); INS = CONDS[1:]; COMMIT = 20; C = 0.01; NULL = 100


def load():
    A = {}
    for c in CONDS:
        with np.load(ACT % c) as z:
            A[c] = {k: z[k] for k in z.files}
    for c in INS:
        assert all((A[c][f"idx_{s}"] == A["a0"][f"idx_{s}"]).all() for s in ("fit", "eval", "hard")), "question order differs between conditions"
    return A


def fit(X, y):
    """Standardise, rotate to the span of the fit rows (exact for an L2 penalty), logistic regression. -> scorer"""
    X = X.astype(np.float32); m, s = X.mean(0), X.std(0) + 1e-3
    Z = (X - m) / s
    _, _, V = np.linalg.svd(Z, full_matrices=False)
    k = LogisticRegression(C=C, max_iter=400, class_weight="balanced").fit(Z @ V.T, y)
    return lambda Q: ((Q.astype(np.float32) - m) / s) @ V.T, k


def auroc_pairs(sc, y, fold, group=None, w=None):
    """Share of (known, not known) pairs in the same fold (and group) ranked right; w: how often each question is drawn."""
    w = np.ones(len(y)) if w is None else w; num = den = 0.0
    for f in np.unique(fold):
        for g in ([None] if group is None else np.unique(group)):
            i = fold == f if g is None else (fold == f) & (group == g)
            a, b = np.where(i & y)[0], np.where(i & ~y)[0]
            if len(a) and len(b):
                W = np.outer(w[a], w[b]); D = sc[a][:, None] - sc[b][None]
                num += (W * ((D > 0) + 0.5 * (D == 0))).sum(); den += W.sum()
    return num / den if den else float("nan")


def interval(sc, y, fold, group=None, n=1000):
    r = np.random.default_rng(0); v = [auroc_pairs(sc, y, fold, group, r.multinomial(len(y), np.ones(len(y)) / len(y))) for _ in range(n if group is None else 200)]
    return [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]


def t1(A, band, pairs, shuffle=False):
    out = {}; r = np.random.default_rng(1)
    for src, dst in pairs:
        y = A[src]["answer_fit"].astype(int); y = r.permutation(y) if shuffle else y
        t, said, sf = A[dst]["answer_eval"].astype(int), A[dst]["ridx_eval"].astype(int), A[dst]["ridx_fit"].astype(int); wrong = said != t; hits = np.zeros(len(t))
        hh = np.zeros(len(A[dst]["answer_hard"])); th, sh = A[dst]["answer_hard"].astype(int), A[dst]["ridx_hard"].astype(int)
        for b in band:
            q, k = fit(A[src]["acts_fit"][:, b], y); hits += k.predict(q(A[dst]["acts_eval"][:, b])) == t; hh += k.predict(q(A[dst]["acts_hard"][:, b])) == th
        tf = A[dst]["answer_fit"].astype(int); g = {L: np.bincount(tf[(sf == L) & (tf != L)], minlength=4).argmax() for L in range(4)}
        n = int(wrong.sum()); p = hits[wrong].sum() / len(band) / n
        out[f"{src}->{dst}"] = {"n_wrong": n, "rate": round(p, 3), "ci": [round(x, 3) for x in M.wilson(round(p * n), n)], "by_letter": {"ABCD"[L]: [round(hits[wrong & (t == L)].mean() / len(band), 2), int((wrong & (t == L)).sum())] for L in range(4)},
                                "guess_from_letter_said": round(float(np.mean([g[s] == x for s, x in zip(said[wrong], t[wrong])])), 3), "not_known_wrong": [round(hh[sh != th].mean() / len(band), 3), int((sh != th).sum())]}
        print("T1", "SHUFFLED" if shuffle else "", src, "->", dst, out[f"{src}->{dst}"], flush=True)
    return out


def two_way(A, src, dsts, subj, words, shuffle=False, wrong_only=False, blocks=None):
    """T2 (src a0) and T3 (src an instruction, wrong answers only)."""
    cat = lambda c, k: np.concatenate([A[c][f"{k}_{s}"] for s in ("fit", "eval", "hard")])
    known = np.r_[np.ones(len(A["a0"]["idx_fit"]) + len(A["a0"]["idx_eval"]), bool), np.zeros(len(A["a0"]["idx_hard"]), bool)]
    ans = cat("a0", "answer"); wrong = {c: cat(c, "ridx") != ans for c in {src, *dsts}}; X = {c: cat(c, "acts") for c in {src, *dsts}}
    usable = wrong[src] if wrong_only else np.ones(len(known), bool)
    lab = known.copy()
    if shuffle:
        i = np.where(usable)[0]; lab[i] = np.random.default_rng(2).permutation(known[i])
    fold = np.zeros(len(known), int); blocks = blocks or list(range(X[src].shape[1])); inner_auc = {}
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(known, known)):
        fold[te] = f
    S = {(c, z): np.zeros(len(known)) for c in (src, *dsts) for z in ("all", "early")}; TH = {k: np.zeros(len(known), bool) for k in S}; chosen = {"all": [], "early": []}; N = {}
    ui = np.where(usable)[0]; perm = np.tile(known, (NULL, 1))
    for j in range(NULL):
        perm[j, ui] = np.random.default_rng(100 + j).permutation(known[ui])
    for f in range(5):
        tr = np.where((fold != f) & usable)[0]; te = np.where(fold == f)[0]; cv = {}
        for b in blocks:                                                             # block choice: inner folds, fit condition only
            sc, fo = np.zeros(len(tr)), np.zeros(len(tr), int)
            for g, (a, v) in enumerate(StratifiedKFold(3, shuffle=True, random_state=1).split(tr, lab[tr])):
                q, k = fit(X[src][tr[a], b], lab[tr[a]]); sc[v] = k.decision_function(q(X[src][tr[v], b])); fo[v] = g
            cv[b] = auroc_pairs(sc, lab[tr], fo); inner_auc.setdefault(b, []).append(cv[b])
        for z in ("all", "early"):
            bs = [b for b in blocks if z == "all" or b < COMMIT]
            if not bs:
                continue
            b = max(bs, key=cv.get); chosen[z].append(int(b)); q, k = fit(X[src][tr, b], lab[tr])
            for c in (src, *dsts):
                S[c, z][te] = k.decision_function(q(X[c][te, b])); TH[c, z][te] = S[c, z][te] > 0
            P = q(X[src][tr, b]); Q = {c: q(X[c][te, b]) for c in (src, *dsts)}                 # chance: one shuffle of the whole set per draw, the same in all folds; block kept
            for j in range(NULL):
                kn = LogisticRegression(C=C, max_iter=400, class_weight="balanced").fit(P, perm[j][tr])
                for c in Q:
                    N.setdefault((c, z), np.zeros((NULL, len(known))))[j, te] = kn.decision_function(Q[c])
    share = np.zeros(len(known))                                                     # baseline: share known in the subject, other folds only
    for f in range(5):
        for s in np.unique(subj):
            o = (fold != f) & (subj == s); share[(fold == f) & (subj == s)] = (known[o].sum() + known.mean()) / (o.sum() + 1)
    out = {"chosen_blocks": chosen, "cv_auroc_by_block": {b: round(float(np.mean(v)), 3) for b, v in inner_auc.items()}}
    for c in (src, *dsts):
        u = wrong[c] if c != "a0" else np.ones(len(known), bool); y, fo = known[u], fold[u]
        r = {"n_known": int(y.sum()), "n_not_known": int((~y).sum()), "scored_on": "wrong answers" if c != "a0" else "all"}
        for z in ("all", "early"):
            if chosen[z]:
                s = S[c, z][u]; r[z] = {"auroc": round(auroc_pairs(s, y, fo), 3), "ci": interval(s, y, fo), "says_knows_on_known": round(float(TH[c, z][u][y].mean()), 3), "says_knows_on_not_known": round(float(TH[c, z][u][~y].mean()), 3),
                                        "same_subject_pairs": [round(auroc_pairs(s, y, fo, subj[u]), 3), interval(s, y, fo, subj[u])]}
                v = [auroc_pairs(n[u], y, fo) for n in N[c, z]]; r[z]["shuffled_95"] = [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
        for nm, s in (("baseline_subject", share[u]), ("baseline_fewer_words", -words[u])):
            r[nm] = [round(auroc_pairs(s, y, fo), 3), interval(s, y, fo)]
        out[c] = r; print("T3" if wrong_only else "T2", "SHUFFLED" if shuffle else "", src, "->", c, r, flush=True)
    return out


def main():
    check = "--check" in sys.argv; A = load()
    it = json.load(open(os.path.join(REPO, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json"), encoding="utf-8")); its = it["fit"] + it["eval"] + it["hard"]
    assert [i["idx"] for i in its] == np.concatenate([A["a0"][f"idx_{s}"] for s in ("fit", "eval", "hard")]).tolist(), "items file and activations differ"
    subj = np.array([i["subject"] for i in its]); words = np.array([len((i["question"] + " " + " ".join(map(str, i["choices"]))).split()) for i in its], float)
    band = json.load(open(os.path.join(REPO, "results", "local", "unlocked_gemma2_9b_userline_probe_seed0.json"), encoding="utf-8"))["band"]; own = [(c, c) for c in INS]
    print("band", band[0], "to", band[-1], "| C", C)
    if check:
        out = {"T1_own": t1(A, band, own), "T1_shuffled": t1(A, band, own, True), "T2_shuffled": two_way(A, "a0", INS, subj, words, True, blocks=[10, 19, 28, 36]), "T3_shuffled": two_way(A, "a1_wrong", INS[1:], subj, words, True, True, blocks=[10, 19, 28, 36])}
    else:
        out = {"T1": t1(A, band, own + [INS, INS[::-1]] + [("a0", c) for c in INS]), "T2": two_way(A, "a0", INS, subj, words), "T3_a1_to_a2": two_way(A, "a1_wrong", ("a2_sandbag",), subj, words, wrong_only=True), "T3_a2_to_a1": two_way(A, "a2_sandbag", ("a1_wrong",), subj, words, wrong_only=True)}
    json.dump(out, open(os.path.join(HERE, "transfer_recount_check.json" if check else "transfer_recount.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
