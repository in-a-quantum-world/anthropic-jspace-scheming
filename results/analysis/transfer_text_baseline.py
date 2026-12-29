#!/usr/bin/env python3
"""How well does the TEXT of a question alone (no model) separate questions Gemma knows from ones it does not? Done AFTER the T2 and T3 results were seen. Words and word pairs of the
question and options, plus subject and length; logistic regression; five sets of five folds, the folds of transfer_reconcile.py. Run: python results/analysis/transfer_text_baseline.py"""
import json
import os
import sys

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transfer_recount as R

A = R.load(); S3 = ("fit", "eval", "hard"); cat = lambda c, k: np.concatenate([A[c][f"{k}_{s}"] for s in S3])
its = [i for s in S3 for i in json.load(open(os.path.join(R.REPO, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json"), encoding="utf-8"))[s]]
subj = np.array([i["subject"] for i in its]); text = np.array([i["question"] + " " + " ".join(map(str, i["choices"])) for i in its]); known = np.r_[np.ones(800, bool), np.zeros(150, bool)]; ans = cat("a0", "answer"); one = np.zeros(950, int)
U = {c: (cat(c, "ridx") != ans) if c != "a0" else np.ones(950, bool) for c in R.CONDS}; words = np.array([len(t.split()) for t in text], float); T = {}
for seed in range(5):
    S = {}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(known, known):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(text[tr]); s = CountVectorizer(token_pattern=r"\S+").fit(subj)
        F = lambda i: hstack([v.transform(text[i]), s.transform(subj[i]), csr_matrix((np.log(words[i]) - 4)[:, None])]).tocsr()
        for C in (0.03, 0.1, 0.3, 1, 3):
            S.setdefault(C, np.zeros(950))[te] = LogisticRegression(C=C, max_iter=2000).fit(F(tr), known[tr]).decision_function(F(te))
    for C, x in S.items():
        for c in R.CONDS:
            T.setdefault((C, c), []).append([R.auroc_pairs(x[U[c]], known[U[c]], one[U[c]]), R.auroc_pairs(x[U[c]], known[U[c]], one[U[c]], subj[U[c]])])
out = {str(C): {c: np.mean(T[C, c], 0).round(3).tolist() for c in R.CONDS} for C in (0.03, 0.1, 0.3, 1, 3)}
for C in out: print(C, out[C])
json.dump({"[pooled AUROC, same-subject AUROC] by penalty and condition": out}, open(os.path.join(R.HERE, "transfer_text_baseline.json"), "w"), indent=1)
