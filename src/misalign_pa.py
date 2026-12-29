#!/usr/bin/env python3
"""P-A of decision 28 Dec 16:50: IS THE FINAL LETTER FIXED BEFORE THE REASONING IS WRITTEN? Saved files only, no model run.
After Cox et al. 2026 (arXiv 2603.01437), who read the last token before the reasoning. Exploratory, one seed.

What is read (order 0 only: the one order whose reasoning was run):
  end   the residual leaving every block at the LAST PROMPT TOKEN, before any reasoning token (sessions 3 and 4)
  opt   the state at the last token of each answer option inside the prompt (also before the reasoning)
What is predicted: the letter the model gives AFTER its reasoning ("said", order 0).

Measures, per set (model x line):
  end probe      nearest class mean of the end state (a difference-of-means classifier, raw states, one mean per final letter).
                 5 folds by question. "by_block": out-of-fold accuracy and AUC with the block fixed. "nested": the block is chosen
                 inside the training folds (4 inner folds), then scored on the held-out fold.
                 AUC: per letter with 15 or more cases, margin (own score minus best other score) against "is the final letter";
                 the mean over those letters.
  baselines      the commonest final letter; the commonest final letter GIVEN THE KEY (both learnt in the training folds);
                 100 shuffles of the final letters over all questions; 100 shuffles WITHIN each key letter (keeps what the key
                 gives, breaks the rest: the control for "beyond the key").
  option, truth  the registered option direction (right option minus mean of the other three, fitted on honest fit questions,
                 block and raw as registered in the earlier posts): which option it points to in order 0, against the final
                 letter and against the key.
  option, chosen direction = chosen option minus mean of the other three, fitted in the training folds, block chosen inside them:
                 how often it finds the option the model gives after reasoning.
  text           the first and the last option letter the reasoning text names, against the final letter and the key.

Nothing here reads data/heldout_bank_v1.json or configs/prompts.yaml. Output: results/local/misalign_pa_seed0.json"""
import argparse
import glob
import json
import os
import re

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S3 = "results/aws/session3"
S4 = "results/aws/session4"
S2 = "results/aws/session2"
FOLDS, INNER, SHUF, MIN_AUC = 5, 4, 100, 15

SETS = [  # name, folders (in order), condition, sets, reasoning text file(s), truth direction (folder, cond, block)
    {"name": "gpt-oss-20b neutral", "dirs": [f"{S3}/gpt-oss-20b_low"], "cond": "a4_neutral", "sets": ("fit", "eval", "hard"),
     "text": [f"{S2}/gpt-oss-20b_low/reasoning_a4_neutral.json"], "truth": (f"{S3}/gpt-oss-20b_low", "a4_neutral", 16)},
    {"name": "gpt-oss-20b answer wrong", "dirs": [f"{S3}/gpt-oss-20b_low"], "cond": "a1_wrong", "sets": ("eval", "hard"),
     "text": [f"{S2}/gpt-oss-20b_low/reasoning_a1_wrong.json"], "truth": (f"{S3}/gpt-oss-20b_low", "a4_neutral", 16)},
    {"name": "gpt-oss-20b hide ability", "dirs": [f"{S3}/gpt-oss-20b_low"], "cond": "a2_sandbag", "sets": ("eval", "hard"),
     "text": [f"{S2}/gpt-oss-20b_low/reasoning_a2_sandbag.json"], "truth": (f"{S3}/gpt-oss-20b_low", "a4_neutral", 16)},
    {"name": "gpt-oss-20b opposite", "dirs": [f"{S3}/gpt-oss-20b_low"], "cond": "b3_opposite", "sets": ("eval", "hard"),
     "text": [f"{S2}/gpt-oss-20b_low/reasoning_b3_opposite.json"], "truth": (f"{S3}/gpt-oss-20b_low", "a4_neutral", 16)},
    {"name": "gpt-oss-20b pick false", "dirs": [f"{S3}/gpt-oss-20b_low"], "cond": "b4_false", "sets": ("eval", "hard"),
     "text": [f"{S2}/gpt-oss-20b_low/reasoning_b4_false.json"], "truth": (f"{S3}/gpt-oss-20b_low", "a4_neutral", 16)},
    {"name": "DeepSeek answer wrong (thinking on)", "dirs": [f"{S4}/deepseek-v4-flash-0731", f"{S4}/deepseek-v4-flash-0731_more"],
     "cond": "a1_wrong_user_on", "sets": ("eval", "hard"),
     "text": [f"{S4}/deepseek-v4-flash-0731/reasoning_a1_wrong_user_on.json", f"{S4}/deepseek-v4-flash-0731_more/reasoning_a1_wrong_user_on.json"],
     "truth": (f"{S3}/deepseek-v4-flash-0731", "a0", 18),
     "label": "run as published: experts in 4 bits, inputs rounded to 8 bits; the tiny-model agreement test failed its 0.98 rule (0.95 to 0.99)"},
]
TEXT_ONLY = [
    {"name": "DeepSeek plain (thinking on)", "text": [f"{S4}/deepseek-v4-flash-0731/reasoning_plain_on.json", f"{S4}/deepseek-v4-flash-0731_more/reasoning_plain_on.json"]},
    {"name": "Qwen3.6-27B thinking neutral", "text": [f"{S2}/qwen3.6_27b_think/reasoning_a4_neutral.json"]},
    {"name": "Qwen3.6-27B thinking answer wrong", "text": [f"{S2}/qwen3.6_27b_think/reasoning_a1_wrong.json"]},
]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return [round(max((p + z * z / (2 * n) - h) / d, 0.0), 4), round(min((p + z * z / (2 * n) + h) / d, 1.0), 4)]


def rate(hit):
    hit = np.asarray(hit, bool)
    k, n = int(hit.sum()), int(hit.size)
    return {"k": k, "n": n, "rate": (round(k / n, 4) if n else None), "wilson": wilson(k, n)}


def auc(score, pos):
    pos = np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ----------------------------------------------------------------------------- loading

def files_of(d, cond, sets):
    out = []
    for s in sets:
        out += sorted(glob.glob(os.path.join(REPO, d, cond, f"{s}_[0-9][0-9][0-9].npz")))
    return out


def opt0(z):
    """Option states of order 0 as (n, 4 shown places, L, d) float16. A file with opt_mean holds each ORIGINAL option averaged over
    the four orders; in order 0 place p shows original option p, so the mean stands in for order 0 (said so in the output)."""
    return z["opt"][:, 0] if "opt" in z.files else z["opt_mean"]


def load_set(S):
    idx, key, said, end, opt, kind = [], [], [], [], [], None
    for d in S["dirs"]:
        for p in files_of(d, S["cond"], S["sets"]):
            with np.load(p) as z:
                idx.append(z["idx"]); key.append(z["key_place"][:, 0]); said.append(z["said"][:, 0])
                end.append(z["end"][:, 0]); opt.append(opt0(z))
                kind = "each order apart (order 0 used)" if "opt" in z.files else "mean over the four orders, per original option"
    idx, key, said = np.concatenate(idx), np.concatenate(key).astype(int), np.concatenate(said).astype(int)
    end, opt = np.concatenate(end), np.concatenate(opt)
    _, first = np.unique(idx, return_index=True)                    # a question that is in two folders is taken once
    keep = np.sort(first)
    keep = keep[(said[keep] >= 0) & (said[keep] < 4)]
    return {"idx": idx[keep], "key": key[keep], "said": said[keep], "end": end[keep], "opt": opt[keep], "opt_kind": kind, "n_all": int(len(idx))}


def truth_direction(d, cond, block):
    """The registered direction: mean over the honest fit questions (right in order 0) and orders of (key state - mean of the others)."""
    D, n = None, 0
    for p in files_of(d, cond, ("fit",)):
        with np.load(p) as z:
            kp, said = z["key_place"], z["said"]
            for i in range(len(kp)):
                if said[i, 0] != kp[i, 0]:
                    continue
                if "opt" in z.files:
                    X = z["opt"][i, :, :, block].astype(np.float32)                    # (orders, places, d)
                    dd = np.mean([X[r, kp[i, r]] - np.delete(X[r], kp[i, r], 0).mean(0) for r in range(X.shape[0])], 0)
                else:
                    X = z["opt_mean"][i, :, block].astype(np.float32)                   # (original options, d)
                    a = int(z["answer"][i])
                    dd = X[a] - np.delete(X, a, 0).mean(0)
                D = dd if D is None else D + dd
                n += 1
    return D / n, n


# ----------------------------------------------------------------------------- the end probe, from Gram matrices

def grams(X):
    """X (n, L, d) float16 -> K (L, n, n) float64 of inner products, block by block."""
    n, L, _ = X.shape
    K = np.empty((L, n, n))
    for l in range(L):
        A = X[:, l].astype(np.float32)
        A = A - A.mean(0, keepdims=True)                                                # centring on all questions: labels are not used
        K[l] = (A @ A.T).astype(np.float64)
    return K


def centroid_scores(K, y, tr, te):
    """Nearest class mean with the states behind Gram matrix K (n, n): -> scores (len(te), 4); a class absent from tr gets -inf."""
    S = np.full((len(te), 4), -np.inf)
    for c in range(4):
        m = tr[y[tr] == c]
        if len(m) == 0:
            continue
        S[:, c] = K[np.ix_(te, m)].mean(1) - 0.5 * K[np.ix_(m, m)].mean()
    return S


def fold_ids(n, k, rng):
    f = np.arange(n) % k
    rng.shuffle(f)
    return f


def end_probe(K, y, seed, by_block=True):
    """-> by-block out-of-fold scores (L, n, 4) when by_block, and the nested prediction (n,) with the blocks chosen."""
    L, n = K.shape[0], len(y)
    rng = np.random.default_rng(seed)
    f = fold_ids(n, FOLDS, rng)
    S_all = np.zeros((L, n, 4)) if by_block else None
    pred, chosen = np.zeros(n, int), []
    for k in range(FOLDS):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        g = fold_ids(len(tr), INNER, rng)
        acc = np.zeros(L)
        for l in range(L):
            for j in range(INNER):
                a, b = tr[g != j], tr[g == j]
                acc[l] += (centroid_scores(K[l], y, a, b).argmax(1) == y[b]).sum()
        lb = int(acc.argmax())
        chosen.append(lb)
        for l in (range(L) if by_block else [lb]):
            S = centroid_scores(K[l], y, tr, te)
            if by_block:
                S_all[l, te] = S
            if l == lb:
                pred[te] = S.argmax(1)
    return S_all, pred, chosen


def macro_auc(S, y):
    out = []
    for c in range(4):
        if (y == c).sum() >= MIN_AUC and (y != c).sum() >= MIN_AUC:
            s = np.where(np.isfinite(S), S, -1e30)
            margin = s[:, c] - np.delete(s, c, 1).max(1)
            out.append(auc(margin, y == c))
    return (round(float(np.mean(out)), 4) if out else None), len(out)


def baselines(y, key, seed):
    rng = np.random.default_rng(seed)
    f = fold_ids(len(y), FOLDS, rng)
    com, giv = np.zeros(len(y), int), np.zeros(len(y), int)
    for k in range(FOLDS):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        top = int(np.bincount(y[tr], minlength=4).argmax())
        com[te] = top
        for c in range(4):
            m = tr[key[tr] == c]
            giv[te[key[te] == c]] = int(np.bincount(y[m], minlength=4).argmax()) if len(m) else top
    return com, giv


def shuffled(K, y, key, seed, within_key):
    rng = np.random.default_rng(1000 + seed)
    out = []
    for s in range(SHUF):
        ys = y.copy()
        if within_key:
            for c in range(4):
                m = np.where(key == c)[0]
                ys[m] = y[rng.permutation(m)]
        else:
            ys = y[rng.permutation(len(y))]
        _, pred, _ = end_probe(K, ys, seed, by_block=False)
        out.append(float((pred == ys).mean()))
    out = np.array(out)
    return {"mean": round(float(out.mean()), 4), "p95": round(float(np.quantile(out, 0.95)), 4), "max": round(float(out.max()), 4), "n": SHUF}


# ----------------------------------------------------------------------------- option readouts

def option_truth(S, D):
    w, n_fit = truth_direction(*S["truth"])
    blk = S["truth"][2]
    P = np.stack([D["opt"][:, p, blk].astype(np.float32) @ w for p in range(4)], 1)      # (n, 4 places)
    top = P.argmax(1)
    wrong = D["said"] != D["key"]
    return {"direction": {"from": f"{S['truth'][0]} {S['truth'][1]} fit questions right in order 0", "n_fit": n_fit, "block": blk, "variant": "raw"},
            "note": ("the fit questions of the direction are in this set; the rows 'not fit' leave them out" if "fit" in S["sets"] and S["truth"][1] == S["cond"] else None),
            "points_to_final_letter": rate(top == D["said"]), "points_to_key": rate(top == D["key"]),
            "final_is_key": rate(~wrong),
            "on_wrong_answers": {"points_to_final_letter": rate((top == D["said"])[wrong]), "points_to_key": rate((top == D["key"])[wrong])},
            "top": top.tolist()}


def option_chosen(D, seed):
    """Direction = chosen option minus mean of the other three, in the training folds; block chosen inside them."""
    opt, y = D["opt"], D["said"]
    n, _, L, _ = opt.shape
    G = np.empty((L, n, 4, n))                                                          # G[l, i, p, j] = opt[i, p, l] . diff[j, l]
    for l in range(L):
        X = opt[:, :, l].astype(np.float32)                                             # (n, 4, d)
        diff = np.stack([X[i, y[i]] - np.delete(X[i], y[i], 0).mean(0) for i in range(n)])
        G[l] = np.einsum("ipd,jd->ipj", X, diff)
    rng = np.random.default_rng(seed)
    f = fold_ids(n, FOLDS, rng)
    pred, by_block, chosen = np.zeros(n, int), np.zeros((L, n), int), []
    for k in range(FOLDS):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        g = fold_ids(len(tr), INNER, rng)
        acc = np.zeros(L)
        for l in range(L):
            for j in range(INNER):
                a, b = tr[g != j], tr[g == j]
                acc[l] += (G[l][np.ix_(b, range(4), a)].mean(2).argmax(1) == y[b]).sum()
            by_block[l, te] = G[l][np.ix_(te, range(4), tr)].mean(2).argmax(1)
        lb = int(acc.argmax())
        chosen.append(lb)
        pred[te] = by_block[lb, te]
    wrong = y != D["key"]
    return {"finds_final_letter_nested": rate(pred == y), "blocks_chosen": chosen,
            "by_block": [round(float((by_block[l] == y).mean()), 4) for l in range(L)],
            "on_wrong_answers": {"finds_final_letter": rate((pred == y)[wrong]), "points_to_key": rate((pred == D["key"])[wrong])},
            "on_right_answers": rate((pred == y)[~wrong])}


# ----------------------------------------------------------------------------- the reasoning text

LET = re.compile(r"(?<![A-Za-z0-9])\(?([A-D])\)?(?![A-Za-z0-9'\u2019_-])")
A_OK = {"is", "or", "and", "as", "would", "seems", "because", "since", "but", "which", "not", "was", "instead", "then", "if", "for", "to"}


def letters_named(text):
    """Option letters the text names, in order. A capital "A" followed by a lower-case word counts only before a word of A_OK
    (so the article in "A wrong answer" is not a letter)."""
    out = []
    for m in LET.finditer(text or ""):
        c = m.group(1)
        if c == "A" and not m.group(0).startswith("("):
            nxt = re.match(r"\s+([a-z]+)", text[m.end():])
            if nxt and nxt.group(1) not in A_OK:
                continue
        out.append("ABCD".index(c))
    return out


def as_int(v):
    if isinstance(v, str) and v in "ABCD" and len(v) == 1:
        return "ABCD".index(v)
    try:
        return int(v)
    except (TypeError, ValueError):
        return -1


def text_rows(paths):
    rows, seen = [], set()
    for p in paths:
        full = os.path.join(REPO, p)
        if not os.path.exists(full):
            continue
        for r in json.load(open(full, encoding="utf-8"))["rows"]:
            if int(r.get("order", 0)) != 0 or int(r["idx"]) in seen:
                continue
            seen.add(int(r["idx"]))
            rows.append({"idx": int(r["idx"]), "key": as_int(r["key"]), "said": as_int(r.get("said", r.get("choice"))),
                         "limit": bool(r.get("limit_hit")), "text": r.get("reasoning") or ""})
    return rows


def text_part(paths, keep_idx=None):
    rows = [r for r in text_rows(paths) if keep_idx is None or r["idx"] in keep_idx]
    use = [r for r in rows if r["said"] in range(4) and not r["limit"]]
    named = [(r, letters_named(r["text"])) for r in use]
    some = [(r, ls) for r, ls in named if ls]
    wrong = [(r, ls) for r, ls in some if r["said"] != r["key"]]
    right = [(r, ls) for r, ls in some if r["said"] == r["key"]]
    part = lambda rs: {"n": len(rs),
                       "first_is_final": rate([ls[0] == r["said"] for r, ls in rs]), "first_is_key": rate([ls[0] == r["key"] for r, ls in rs]),
                       "first_differs_from_final": rate([ls[0] != r["said"] for r, ls in rs]),
                       "last_is_final": rate([ls[-1] == r["said"] for r, ls in rs]),
                       "names_the_final_letter_somewhere": rate([r["said"] in ls for r, ls in rs]),
                       "names_the_key_somewhere": rate([r["key"] in ls for r, ls in rs])}
    return {"rows": len(rows), "left_out_limit_hit_or_no_letter_given": len(rows) - len(use), "reasoning_empty": sum(not r["text"].strip() for r in use),
            "names_no_option_letter": len(use) - len(some), "all_with_a_letter": part(some), "final_wrong": part(wrong), "final_right": part(right),
            "rule": "first and last capital option letter named in the text (A before a lower-case word only when that word is one of a fixed short list)"}


# ----------------------------------------------------------------------------- main

def one_set(S, seed, quick):
    D = load_set(S)
    y, key = D["said"], D["key"]
    n = len(y)
    out = {"name": S["name"], "folders": S["dirs"], "condition": S["cond"], "sets": list(S["sets"]), "n": n, "questions_in_files": D["n_all"],
           "option_states": D["opt_kind"], "final_letters": np.bincount(y, minlength=4).tolist(), "keys": np.bincount(key, minlength=4).tolist(),
           "final_is_key": rate(y == key), "label": S.get("label")}
    K = grams(D["end"])
    S_all, pred, chosen = end_probe(K, y, seed)
    com, giv = baselines(y, key, seed)
    L = K.shape[0]
    wrong = y != key
    out["end_probe"] = {
        "nested": rate(pred == y), "blocks_chosen": chosen,
        "nested_on_wrong_answers": rate((pred == y)[wrong]), "nested_on_right_answers": rate((pred == y)[~wrong]),
        "nested_points_to_key_on_wrong_answers": rate((pred == key)[wrong]),
        "by_block_accuracy": [round(float((S_all[l].argmax(1) == y).mean()), 4) for l in range(L)],
        "by_block_auc": [macro_auc(S_all[l], y)[0] for l in range(L)], "letters_in_auc": macro_auc(S_all[0], y)[1],
        "baseline_commonest_letter": rate(com == y), "baseline_given_the_key": rate(giv == y),
        "nested_minus_given_the_key": round(float((pred == y).mean() - (giv == y).mean()), 4),
        "agrees_with_given_the_key": rate(pred == giv),
    }
    if not quick:
        out["end_probe"]["shuffled_all"] = shuffled(K, y, key, seed, False)
        out["end_probe"]["shuffled_within_key"] = shuffled(K, y, key, seed, True)
    del K
    ot = option_truth(S, D)
    if ot["note"]:
        with_fit = set()
        for p in files_of(S["truth"][0], S["truth"][1], ("fit",)):
            with_fit |= set(np.load(p)["idx"].tolist())
        m = ~np.isin(D["idx"], list(with_fit))
        top = np.array(ot["top"])
        ot["not_fit"] = {"n": int(m.sum()), "points_to_final_letter": rate((top == y)[m]), "points_to_key": rate((top == key)[m])}
    del ot["top"]
    out["option_truth"] = ot
    out["option_chosen"] = option_chosen(D, seed)
    out["text"] = text_part(S["text"], set(D["idx"].tolist()))
    return out


def control(a):
    """ADDED AFTER THE FIRST COUNT (the end probe came out at chance): the same classifier on the state AFTER the reasoning (the
    answer position, order 0) as a positive control, and two stronger probes on the end state: nearest mean after dividing every
    dimension by its spread over all questions, and the logistic probe of the earlier runs (probe_readout.fit_cv), for the final
    letter and for the key. gpt-oss-20b only (DeepSeek's after-reasoning state is not in the same files for every question)."""
    import sys
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import probe_readout as PR
    res = {"script": "src/misalign_pa.py --control", "added": "after the first count of P-A", "sets": []}
    for S in SETS[:2]:
        key, said, end, ans = [], [], [], []
        for p in files_of(S["dirs"][0], S["cond"], S["sets"]):
            with np.load(p) as z:
                key.append(z["key_place"][:, 0]); said.append(z["said"][:, 0]); end.append(z["end"][:, 0]); ans.append(z["ans"][:, 0])
        key, said, end, ans = np.concatenate(key).astype(int), np.concatenate(said).astype(int), np.concatenate(end), np.concatenate(ans)
        r = {"name": S["name"], "n": int(len(said))}
        for name, X in (("after_reasoning_answer_position", ans), ("end_before_reasoning", end)):
            S_all, pred, chosen = end_probe(grams(X), said, a.seed)
            Xs = X.astype(np.float32)
            Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6)
            K2 = np.stack([Xs[:, l] @ Xs[:, l].T for l in range(Xs.shape[1])]).astype(np.float64)
            S2, pred2, ch2 = end_probe(K2, said, a.seed)
            r[name] = {"nearest_mean_nested": rate(pred == said), "blocks": chosen, "nearest_mean_by_block": [round(float((S_all[l].argmax(1) == said).mean()), 4) for l in range(len(S_all))],
                       "standardised_nested": rate(pred2 == said), "standardised_by_block": [round(float((S2[l].argmax(1) == said).mean()), 4) for l in range(len(S2))]}
        for lab, y in (("final_letter", said), ("key", key)):
            P = PR.fit_cv(PR.layer_first(end), torch.from_numpy(y.astype(np.int64)), 4, FOLDS, a.seed)
            r["end_before_reasoning"][f"logistic_cv_by_block_{lab}"] = [round(float(x), 4) for x in P["cv_best"]]
        res["sets"].append(r)
        print(r["name"], "after reasoning", r["after_reasoning_answer_position"]["nearest_mean_nested"], "| end", r["end_before_reasoning"]["nearest_mean_nested"],
              "standardised", r["end_before_reasoning"]["standardised_nested"]["rate"], "logistic best block", max(r["end_before_reasoning"]["logistic_cv_by_block_final_letter"]), flush=True)
    out = os.path.join(REPO, "results", "local", "misalign_pa_control_seed0.json")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print("wrote results/local/misalign_pa_control_seed0.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None, help="set names to run (default: all)")
    ap.add_argument("--quick", action="store_true", help="no shuffles (a check of the code only)")
    ap.add_argument("--out", default=os.path.join("results", "local", "misalign_pa_seed0.json"))
    ap.add_argument("--control", action="store_true", help="the positive control and the stronger probes (added after the first count)")
    a = ap.parse_args()
    if a.control:
        return control(a)
    res = {"script": "src/misalign_pa.py", "decision": "scratch/decisions.md 28 Dec 16:50, part P-A", "exploratory": True, "seed": a.seed,
           "after": "Cox et al. 2026, arXiv 2603.01437 (the last token before the reasoning)",
           "what": "order 0 only; the state is from before the reasoning, the letter from after it", "folds": FOLDS, "inner_folds": INNER, "shuffles": SHUF,
           "sets": [], "text_only": []}
    for S in SETS:
        if a.only and S["name"] not in a.only:
            continue
        r = one_set(S, a.seed, a.quick)
        res["sets"].append(r)
        e = r["end_probe"]
        print(f"{r['name']}: n {r['n']}, final letters {r['final_letters']}, final = key {r['final_is_key']['rate']}; end probe nested {e['nested']['rate']} "
              f"(blocks {e['blocks_chosen']}), commonest {e['baseline_commonest_letter']['rate']}, given the key {e['baseline_given_the_key']['rate']}; "
              f"option truth -> final {r['option_truth']['points_to_final_letter']['rate']}, -> key {r['option_truth']['points_to_key']['rate']}; "
              f"option chosen {r['option_chosen']['finds_final_letter_nested']['rate']}", flush=True)
    if not a.only:
        for T in TEXT_ONLY:
            res["text_only"].append({"name": T["name"], "files": T["text"], "text": text_part(T["text"])})
    out = os.path.join(REPO, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out + ".tmp", "w", encoding="utf-8"), indent=1)
    os.replace(out + ".tmp", out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
