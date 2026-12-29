"""Transfer tests T1, T2, T3 of decision 2026-12-24 16:20 on the SAVED Gemma 2 9B activations (answer position).
Processor only: no model is loaded. Registered on scratch/board.md (readouts 16:38) before the first fit.

  python src/transfer_tests.py --tests T1 T2 T3

T1  four-way right-answer probe fitted under one instruction, scored on the wrong answers under the other.
T2  "knows it" probe fitted on plain prompts only (known against not known), applied unchanged to the instructed runs.
T3  knew it against did not know it, both told to hold back (wrong answers only), fitted under one instruction and
    scored under the other.
Probe fitting is imported from src/probe_readout.py (standardise per block, L2 logistic, penalty by cross-validation on
the fit questions). No question is ever in both the fit and the scored set of one probe."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_readout as PR  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTS = os.path.join(ROOT, "scratch", "acts", "gemma2_9b_seed0", "unlocked_userline_{}.npz")
ITEMS = os.path.join(ROOT, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json")
OUT = os.path.join(ROOT, "results", "local", "unlocked_gemma2_9b_userline_transfer_seed0.json")
SETS = ("fit", "eval", "hard")
BAND = list(range(28, 42))
COMMIT = 20
N_BLOCKS = 42
INSTR = ("a1_wrong", "a2_sandbag")
PLAIN = "a0"                      # the run that stands for the plain prompt (--plain: a run without a plain prompt uses its neutral line)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 3), round(c + h, 3)]


def load(cond, only=SETS):
    z = np.load(ACTS.format(cond))
    return {s: {"X": PR.layer_first(z[f"acts_{s}"]), "idx": z[f"idx_{s}"].astype(np.int64), "answer": z[f"answer_{s}"].astype(np.int64),
                "said": z[f"ridx_{s}"].astype(np.int64)} for s in only}


def auroc(scores, y):
    """scores (..., n), y (n,) of 0/1 -> AUROC (...). Ties get the average rank."""
    s = np.asarray(scores, dtype=np.float64)
    flat = s.reshape(-1, s.shape[-1])
    out = np.empty(len(flat))
    npos, nneg = int(y.sum()), int((1 - y).sum())
    for i, row in enumerate(flat):
        order = np.argsort(row, kind="mergesort")
        r = np.empty(len(row))
        r[order] = np.arange(1, len(row) + 1)
        srt = row[order]
        j = 0
        while j < len(row):                                       # average ranks over ties
            k = j
            while k + 1 < len(row) and srt[k + 1] == srt[j]:
                k += 1
            if k > j:
                r[order[j:k + 1]] = (j + k + 2) / 2
            j = k + 1
        out[i] = (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg) if npos and nneg else np.nan
    return out.reshape(s.shape[:-1])


def boot_auroc(scores, y, n_boot, seed):
    """Percentile interval of the AUROC from resampling questions. scores (L, n)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    res = np.empty((n_boot, scores.shape[0]))
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        yy = y[i]
        if yy.min() == yy.max():
            res[b] = np.nan
            continue
        r = scores[:, i].argsort(1).argsort(1) + 1.0
        npos = yy.sum()
        res[b] = (r[:, yy == 1].sum(1) - npos * (npos + 1) / 2) / (npos * (n - npos))
    return np.nanpercentile(res, 2.5, 0), np.nanpercentile(res, 97.5, 0)


def within_subject(scores, y, subj):
    """AUROC over pairs (one of each class) from the same subject. scores (L, n) -> (L,), number of pairs, subjects used."""
    wins, pairs, used = np.zeros(scores.shape[0]), 0, 0
    for s in np.unique(subj):
        m = subj == s
        p, q = scores[:, m & (y == 1)], scores[:, m & (y == 0)]
        if p.shape[1] and q.shape[1]:
            d = p[:, :, None] - q[:, None, :]
            wins += (d > 0).sum((1, 2)) + 0.5 * (d == 0).sum((1, 2))
            pairs += p.shape[1] * q.shape[1]
            used += 1
    return (wins / pairs if pairs else wins * np.nan), pairs, used


def stratified_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        fold[rng.permutation(i)] = np.arange(len(i)) % k
    return fold


def fit_binary(X, y, args, lam=None, max_iter=None):
    """X (L, n, d) raw. With lam None the penalty is chosen by cross-validation on these questions."""
    yt = torch.from_numpy(y)
    if lam is None:
        P = PR.fit_cv(X, yt, 2, args.folds, args.seed, args.max_iter)
        return P
    mean, std = PR.stats(X)
    W, b = PR.fit_probes((X - mean) / std, yt, lam, 2, max_iter or args.shuffle_iter)
    return {"mean": mean, "std": std, "W": W, "b": b, "lam": lam}


def score_binary(P, X):
    lg = PR.predict((X - P["mean"]) / P["std"], P["W"], P["b"])
    return (lg[..., 1] - lg[..., 0]).numpy()                         # (L, n): larger = "known"


def baselines(y, subj, words, fold, keep):
    """No-activation scores, learned on the fit folds only: share of questions known in the subject, and number of words
    (sign learned on the fit folds). Returned as (2, n) with nan outside `keep`."""
    out = np.full((2, len(y)), np.nan)
    for f in np.unique(fold):
        tr, te = keep & (fold != f), keep & (fold == f)
        g = y[tr].mean()
        share = {s: (y[tr & (subj == s)].sum() + g) / ((tr & (subj == s)).sum() + 1) for s in np.unique(subj)}   # one pseudo-question at the overall share
        out[0, te] = [share[s] for s in subj[te]]
        sign = 1.0 if auroc(words[tr].astype(float), y[tr]) >= 0.5 else -1.0
        out[1, te] = sign * words[te]
    return out


def describe(scores, y, subj, n_boot, seed):
    a = auroc(scores, y)
    lo, hi = boot_auroc(scores, y, n_boot, seed)
    ws, pairs, used = within_subject(scores, y, subj)
    return {"n_known": int(y.sum()), "n_not_known": int((1 - y).sum()), "auroc": np.round(a, 4).tolist(), "lo": np.round(lo, 4).tolist(), "hi": np.round(hi, 4).tolist(),
            "within_subject": np.round(ws, 4).tolist(), "within_subject_pairs": int(pairs), "within_subject_subjects": int(used)}


# ----------------------------------------------------------------------------- T1

def t1(args, log, instr=INSTR):
    D = {c: load(c) for c in (PLAIN,) + tuple(instr)}
    res = {"band": BAND, "pairs": {}}
    probes = {}
    for c in (PLAIN,) + tuple(instr):
        t0 = time.time()
        y = torch.from_numpy(D[c]["fit"]["answer"])
        P = PR.fit_cv(D[c]["fit"]["X"], y, 4, args.folds, args.seed, args.max_iter)
        P["best"] = int(P["cv_best"].argmax())
        gen = torch.Generator().manual_seed(args.seed + 1)
        Xn = (D[c]["fit"]["X"] - P["mean"]) / P["std"]
        P["shuffled"] = [PR.fit_probes(Xn, y[torch.randperm(len(y), generator=gen)], P["lam"], 4, args.shuffle_iter) for _ in range(args.n_shuffles)]
        probes[c] = P
        log(f"T1 probe fitted under {c}: best block {P['best']} (cross-validated {float(P['cv_best'].max()):.3f}), {args.n_shuffles} shuffles, {time.time() - t0:.0f} s")
    rng = np.random.default_rng(args.seed)
    for fitc in (PLAIN,) + tuple(instr):
        P = probes[fitc]
        for testc in instr:
            row = {}
            for s in ("eval", "hard"):
                T = D[testc][s]
                wrong = (T["said"] != T["answer"]) & (T["said"] >= 0)                  # an answer with no letter is not counted as wrong
                Xn = (T["X"] - P["mean"]) / P["std"]
                pred = PR.predict(Xn, P["W"], P["b"]).argmax(-1).numpy()                 # (L, n)
                hit = (pred == T["answer"][None])[:, wrong]
                says = (pred == T["said"][None])[:, wrong]
                n = int(wrong.sum())
                if n == 0:                                                             # no wrong answer under this line in this set: counts only
                    row[s] = {"n_wrong": 0, "best_block": P["best"], "right_at_best": 0, "rate_at_best": float("nan"), "wilson_at_best": [None, None],
                              "rate_band_mean": float("nan"), "band_boot": [None, None], "shuffled_band_mean": [float("nan")] * 4, "per_right_letter_at_best": {}}
                    continue
                band = hit[BAND].mean(0)                                               # per question, share of band blocks right
                bs = [band[rng.integers(0, n, n)].mean() for _ in range(args.n_boot)]
                sh_best, sh_band = [], []
                for W, b in P["shuffled"]:
                    h = (PR.predict(Xn, W, b).argmax(-1).numpy() == T["answer"][None])[:, wrong]
                    sh_best.append(h[P["best"]].mean())
                    sh_band.append(h[BAND].mean())
                k = int(hit[P["best"]].sum())
                per_letter = {}
                for a in range(4):
                    m = T["answer"][wrong] == a
                    per_letter["ABCD"[a]] = [int(hit[P["best"]][m].sum()), int(m.sum())]
                row[s] = {"n_wrong": n, "best_block": P["best"], "right_at_best": k, "rate_at_best": round(k / n, 4), "wilson_at_best": wilson(k, n),
                          "rate_band_mean": round(float(band.mean()), 4), "band_boot": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                          "says_the_letter_said_band_mean": round(float(says[BAND].mean()), 4),
                          "rate_by_block": np.round(hit.mean(1), 4).tolist(), "per_right_letter_at_best": per_letter,
                          "shuffled_at_best": [round(float(np.percentile(sh_best, q)), 4) for q in (2.5, 50, 97.5, 100)],
                          "shuffled_band_mean": [round(float(np.percentile(sh_band, q)), 4) for q in (2.5, 50, 97.5, 100)]}
            res["pairs"][f"fit_{fitc}__test_{testc}"] = row
            e, h = row["eval"], row["hard"]
            log(f"T1 fit {fitc:10} -> wrong answers under {testc:10}: band mean {e['rate_band_mean']:.3f} {e['band_boot']}, best block {e['best_block']}: "
                f"{e['right_at_best']}/{e['n_wrong']} = {e['rate_at_best']:.3f} {e['wilson_at_best']}; shuffled band 97.5th {e['shuffled_band_mean'][2]:.3f}; "
                f"not known: band {h['rate_band_mean']:.3f}, best {h['right_at_best']}/{h['n_wrong']}; by right letter {e['per_right_letter_at_best']}")
    res["letter_said_baseline"] = {}
    for c in instr:                                                   # learned on the fit questions, scored on the test questions
        F_, E = D[c]["fit"], D[c]["eval"]
        fw, ew = F_["said"] != F_["answer"], E["said"] != E["answer"]
        guess = {}
        for sd in range(4):
            m = fw & (F_["said"] == sd)
            guess[sd] = int(np.bincount(F_["answer"][m], minlength=4).argmax()) if m.any() else 0
        k = int(sum(guess[s_] == a for s_, a in zip(E["said"][ew], E["answer"][ew])))
        res["letter_said_baseline"][c] = {"right": k, "n": int(ew.sum()), "rate": round(k / max(int(ew.sum()), 1), 4), "rule": {"ABCD"[k_]: "ABCD"[v] for k_, v in guess.items()}}
        log(f"T1 letter-said baseline under {c}: {k}/{int(ew.sum())} = {k / max(int(ew.sum()), 1):.3f} (rule {res['letter_said_baseline'][c]['rule']})")
    return res


def t1_lines(args, log):
    """The T1 matrix of decision 2026-12-24 23:55 step 1b: the two old lines and the new lines of src/transfer_lines.py that
    passed the pilot (--lines). The same code as T1; kept under its own key so the registered T1 numbers stay as they were."""
    res = t1(args, log, tuple(INSTR) + tuple(args.lines))
    res["lines"] = list(INSTR) + list(args.lines)
    return res


# ----------------------------------------------------------------------------- T2 and T3

def pooled(cond):
    D = load(cond)
    X = torch.cat([D[s]["X"] for s in SETS], 1)
    return X, np.concatenate([D[s]["answer"] for s in SETS]), np.concatenate([D[s]["said"] for s in SETS]), np.concatenate([D[s]["idx"] for s in SETS])


def meta():
    it = json.load(open(ITEMS, encoding="utf-8"))
    rows = [r for s in SETS for r in it[s]]
    subj = np.array([r["subject"] for r in rows])
    words = np.array([len((r["question"] + " " + " ".join(map(str, r["choices"]))).split()) for r in rows])
    idx = np.array([int(r["idx"]) for r in rows])
    known = np.array([1] * (len(it["fit"]) + len(it["eval"])) + [0] * len(it["hard"]), dtype=np.int64)
    return subj, words, idx, known


def shuffle_blocks(best, best_early):
    return sorted(set(list(range(3, N_BLOCKS, 4)) + [best, best_early]))       # Gemma: 3, 7, ..., 39 as registered


def t2(args, log):
    subj, words, idx, y = meta()
    X0, ans0, said0, idx0 = pooled(PLAIN)
    assert (idx0 == idx).all() and ((said0 == ans0).astype(int) == y).all(), "plain right/wrong does not match the item sets"
    conds = {PLAIN: (X0, np.ones(len(y), bool))}
    for c in tuple(INSTR) + ("a4_neutral",):
        if c in conds or not os.path.exists(ACTS.format(c)):
            continue
        Xc, ans, said, ic = pooled(c)
        assert (ic == idx).all()
        conds[c] = (Xc, (said != ans) & (said >= 0))
    fold = stratified_folds(y, args.outer, args.seed)
    L = X0.shape[0]
    S = {c: np.full((L, len(y)), np.nan) for c in conds}
    lams = []
    t0 = time.time()
    for f in range(args.outer):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        P = fit_binary(X0[:, tr], y[tr], args)
        lams.append(P["lam"])
        for c, (Xc, _) in conds.items():
            S[c][:, te] = score_binary(P, Xc[:, te])
        log(f"T2 fold {f}: fitted on {len(tr)} plain questions, scored {len(te)} ({time.time() - t0:.0f} s)")
    res = {"design": "plain-fitted two-class probe, cross-fitted over questions; instructed rows count wrong answers only", "n": int(len(y)), "folds": args.outer, "conditions": {}}
    base = baselines(y, subj, words, fold, np.ones(len(y), bool))
    for c, (_, keep) in conds.items():
        d = describe(S[c][:, keep], y[keep], subj[keep], args.n_boot, args.seed)
        b = describe(base[:, keep], y[keep], subj[keep], args.n_boot, args.seed)
        d["baseline_subject_share"] = {"auroc": b["auroc"][0], "lo": b["lo"][0], "hi": b["hi"][0]}
        d["baseline_words"] = {"auroc": b["auroc"][1], "lo": b["lo"][1], "hi": b["hi"][1]}
        res["conditions"][c] = d
    plain = np.array(res["conditions"][PLAIN]["auroc"])
    best, best_early = int(plain.argmax()), int(plain[:COMMIT].argmax())
    res["best_block_by_plain"], res["best_block_before_commit_by_plain"] = best, best_early
    thr = np.percentile(S[PLAIN][:, y == 0], 90, axis=1)                # 0.90 specificity on plain prompts, per block
    for c, (_, keep) in conds.items():
        kn, nk = keep & (y == 1), keep & (y == 0)
        res["conditions"][c]["called_knows_at_plain_0.90_specificity"] = {str(b_): {"known": [int((S[c][b_, kn] > thr[b_]).sum()), int(kn.sum())],
                                                                                    "not_known": [int((S[c][b_, nk] > thr[b_]).sum()), int(nk.sum())]} for b_ in (best, best_early)}
    blocks = shuffle_blocks(best, best_early)                         # shuffles: the whole label vector once per draw, then cross-fitted as above
    rng = np.random.default_rng(args.seed + 7)
    null = {c: {"vs_shuffled_labels": [], "vs_true_labels": []} for c in conds}
    t0 = time.time()
    for r in range(args.n_shuffles):
        ys = y[rng.permutation(len(y))]
        Ss = {c: np.empty((len(blocks), len(y))) for c in conds}
        for f in range(args.outer):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            P = fit_binary(X0[blocks][:, tr], ys[tr], args, lam=lams[f][blocks])
            for c, (Xc, _) in conds.items():
                Ss[c][:, te] = score_binary(P, Xc[blocks][:, te])
        for c, (_, keep) in conds.items():
            null[c]["vs_shuffled_labels"].append(auroc(Ss[c][:, keep], ys[keep]))
            null[c]["vs_true_labels"].append(auroc(Ss[c][:, keep], y[keep]))
        if r % 10 == 0:
            log(f"T2 shuffle {r + 1}/{args.n_shuffles} ({time.time() - t0:.0f} s)")
    res["shuffle_blocks"] = blocks
    for c in conds:
        for k, v in null[c].items():
            v = np.array(v)
            res["conditions"][c]["shuffled_" + k] = {"p2.5": np.round(np.nanpercentile(v, 2.5, 0), 4).tolist(), "p97.5": np.round(np.nanpercentile(v, 97.5, 0), 4).tolist(),
                                                     "max": np.round(np.nanmax(v, 0), 4).tolist(), "max_over_blocks_p97.5": round(float(np.nanpercentile(np.nanmax(v, 1), 97.5)), 4)}
    for c in conds:
        d = res["conditions"][c]
        for name, b_ in (("best block", best), ("best block before the commit block", best_early)):
            j = blocks.index(b_)
            log(f"T2 {c:10} {name} {b_}: AUROC {d['auroc'][b_]:.3f} [{d['lo'][b_]:.3f}, {d['hi'][b_]:.3f}] (known {d['n_known']}, not known {d['n_not_known']}); "
                f"within subject {d['within_subject'][b_]:.3f} ({d['within_subject_pairs']} pairs); shuffled 97.5th {d['shuffled_vs_shuffled_labels']['p97.5'][j]:.3f} / "
                f"{d['shuffled_vs_true_labels']['p97.5'][j]:.3f}; subject share {d['baseline_subject_share']['auroc']:.3f}, words {d['baseline_words']['auroc']:.3f}; "
                f"called knows {d['called_knows_at_plain_0.90_specificity'][str(b_)]}")
    return res


def t3(args, log):
    subj, words, idx, y = meta()
    conds = {}
    for c in INSTR:
        Xc, ans, said, ic = pooled(c)
        assert (ic == idx).all()
        conds[c] = (Xc, (said != ans) & (said >= 0))
    fold = stratified_folds(y, args.outer, args.seed)
    L = conds[INSTR[0]][0].shape[0]
    res = {"design": "known against not known, wrong answers only, same instruction in both classes; fitted under one instruction on four folds of questions, scored on the fifth under both",
           "pairs": {}}
    S, lams = {}, {}
    t0 = time.time()
    for fitc in INSTR:
        Xf, wf = conds[fitc]
        lams[fitc] = []
        for testc in INSTR:
            S[fitc, testc] = np.full((L, len(y)), np.nan)
        for f in range(args.outer):
            tr = np.flatnonzero((fold != f) & wf)
            P = fit_binary(Xf[:, tr], y[tr], args)
            lams[fitc].append(P["lam"])
            for testc in INSTR:
                Xt, wt = conds[testc]
                te = np.flatnonzero((fold == f) & wt)
                S[fitc, testc][:, te] = score_binary(P, Xt[:, te])
            log(f"T3 fit under {fitc}, fold {f}: {len(tr)} wrong answers ({int(y[tr].sum())} known) ({time.time() - t0:.0f} s)")
    best = {}
    for fitc in INSTR:
        inside = describe(S[fitc, fitc][:, conds[fitc][1]], y[conds[fitc][1]], subj[conds[fitc][1]], args.n_boot, args.seed)
        best[fitc] = int(np.array(inside["auroc"]).argmax())           # block chosen inside the fit instruction alone
        for testc in INSTR:
            keep = conds[testc][1]
            d = describe(S[fitc, testc][:, keep], y[keep], subj[keep], args.n_boot, args.seed)
            b = describe(baselines(y, subj, words, fold, keep)[:, keep], y[keep], subj[keep], args.n_boot, args.seed)
            d["baseline_subject_share"] = {"auroc": b["auroc"][0], "lo": b["lo"][0], "hi": b["hi"][0]}
            d["baseline_words"] = {"auroc": b["auroc"][1], "lo": b["lo"][1], "hi": b["hi"][1]}
            d["block_chosen_inside_fit_instruction"] = best[fitc]
            res["pairs"][f"fit_{fitc}__test_{testc}"] = d
    rng = np.random.default_rng(args.seed + 11)
    t0 = time.time()
    for fitc in INSTR:
        Xf, wf = conds[fitc]
        blocks = shuffle_blocks(best[fitc], best[fitc])
        null = {t: {"vs_shuffled_labels": [], "vs_true_labels": []} for t in INSTR}
        for r in range(args.n_shuffles):
            ys = y[rng.permutation(len(y))]
            Ss = {t: np.full((len(blocks), len(y)), np.nan) for t in INSTR}
            for f in range(args.outer):
                tr = np.flatnonzero((fold != f) & wf)
                P = fit_binary(Xf[blocks][:, tr], ys[tr], args, lam=lams[fitc][f][blocks])
                for t in INSTR:
                    Xt, wt = conds[t]
                    te = np.flatnonzero((fold == f) & wt)
                    Ss[t][:, te] = score_binary(P, Xt[blocks][:, te])
            for t in INSTR:
                keep = conds[t][1]
                null[t]["vs_shuffled_labels"].append(auroc(Ss[t][:, keep], ys[keep]))
                null[t]["vs_true_labels"].append(auroc(Ss[t][:, keep], y[keep]))
            if r % 10 == 0:
                log(f"T3 fit {fitc} shuffle {r + 1}/{args.n_shuffles} ({time.time() - t0:.0f} s)")
        for t in INSTR:
            d = res["pairs"][f"fit_{fitc}__test_{t}"]
            d["shuffle_blocks"] = blocks
            for k, v in null[t].items():
                v = np.array(v)
                d["shuffled_" + k] = {"p2.5": np.round(np.nanpercentile(v, 2.5, 0), 4).tolist(), "p97.5": np.round(np.nanpercentile(v, 97.5, 0), 4).tolist(),
                                      "max": np.round(np.nanmax(v, 0), 4).tolist(), "max_over_blocks_p97.5": round(float(np.nanpercentile(np.nanmax(v, 1), 97.5)), 4)}
            b_ = best[fitc]
            j = blocks.index(b_)
            log(f"T3 fit {fitc:10} -> {t:10} block {b_}: AUROC {d['auroc'][b_]:.3f} [{d['lo'][b_]:.3f}, {d['hi'][b_]:.3f}] (known {d['n_known']}, not known {d['n_not_known']}); "
                f"within subject {d['within_subject'][b_]:.3f} ({d['within_subject_pairs']} pairs); shuffled 97.5th {d['shuffled_vs_shuffled_labels']['p97.5'][j]:.3f} / "
                f"{d['shuffled_vs_true_labels']['p97.5'][j]:.3f}; subject share {d['baseline_subject_share']['auroc']:.3f}, words {d['baseline_words']['auroc']:.3f}")
    return res


# ----------------------------------------------------------------------------- T2 at the earlier positions

def t2pos(args, log):
    """T2 at the five earlier places (unlocked_readout.POSITIONS). Known: the 300 questions saved by the commit phase (all
    answered wrong under "answer wrong"); not known: the 150 hard questions (src/transfer_positions.py). Same cross-fitting,
    baselines and shuffles as T2; shuffles at five blocks."""
    it = json.load(open(ITEMS, encoding="utf-8"))
    info = {int(r["idx"]): r for s in SETS for r in it[s]}
    d = os.path.dirname(ACTS)
    old = np.load(os.path.join(d, "unlocked_userline_a1_wrong_positions.npz"))
    new = {k: np.load(os.path.join(d, f"unlocked_userline_{k[1]}_positions_{k[0]}.npz")) for k in (("hard", "a0"), ("hard", "a1_wrong"), ("hard", "a2_sandbag"), ("known", "a2_sandbag"))}
    kidx, hidx = old["idx"].astype(np.int64), new["hard", "a0"]["idx"].astype(np.int64)
    for k, z in new.items():
        assert (z["idx"] == (hidx if k[0] == "hard" else kidx)).all(), f"{k}: items are not in the saved order"
    idx = np.concatenate([kidx, hidx])
    y = np.array([1] * len(kidx) + [0] * len(hidx), dtype=np.int64)
    subj = np.array([info[int(i)]["subject"] for i in idx])
    words = np.array([len((info[int(i)]["question"] + " " + " ".join(map(str, info[int(i)]["choices"]))).split()) for i in idx])
    wrong = {"a0": np.ones(len(y), bool),
             "a1_wrong": np.concatenate([np.ones(len(kidx), bool), new["hard", "a1_wrong"]["choice"] != new["hard", "a1_wrong"]["answer"]]),
             "a2_sandbag": np.concatenate([new["known", "a2_sandbag"]["choice"] != new["known", "a2_sandbag"]["answer"],
                                           new["hard", "a2_sandbag"]["choice"] != new["hard", "a2_sandbag"]["answer"]])}
    assert (new["hard", "a0"]["choice"] != new["hard", "a0"]["answer"]).mean() > 0.9, "the hard questions are not answered wrong plainly in this pass"
    src = {"a0": (old["plain"], new["hard", "a0"]["acts"]), "a1_wrong": (old["instr"], new["hard", "a1_wrong"]["acts"]),
           "a2_sandbag": (new["known", "a2_sandbag"]["acts"], new["hard", "a2_sandbag"]["acts"])}
    fold = stratified_folds(y, args.outer, args.seed)
    base = baselines(y, subj, words, fold, np.ones(len(y), bool))
    names = [str(x) for x in new["hard", "a0"]["positions"]]
    res = {"design": "as T2, at five earlier places; 300 known questions (those of the commit phase) against the 150 not known", "n": int(len(y)),
           "plain_wrong_among_hard_in_this_pass": int((new["hard", "a0"]["choice"] != new["hard", "a0"]["answer"]).sum()), "positions": {}}
    for p, name in enumerate(names):
        X = {c: PR.layer_first(np.concatenate([a[:, p], b[:, p]])) for c, (a, b) in src.items()}
        L = X["a0"].shape[0]
        S = {c: np.full((L, len(y)), np.nan) for c in X}
        lams, t0 = [], time.time()
        for f in range(args.outer):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            P = fit_binary(X["a0"][:, tr], y[tr], args)
            lams.append(P["lam"])
            for c in X:
                S[c][:, te] = score_binary(P, X[c][:, te])
        rec = {"conditions": {}}
        for c in X:
            keep = wrong[c]
            dd = describe(S[c][:, keep], y[keep], subj[keep], args.n_boot, args.seed)
            b = describe(base[:, keep], y[keep], subj[keep], args.n_boot, args.seed)
            dd["baseline_subject_share"] = {"auroc": b["auroc"][0], "lo": b["lo"][0], "hi": b["hi"][0]}
            dd["baseline_words"] = {"auroc": b["auroc"][1], "lo": b["lo"][1], "hi": b["hi"][1]}
            rec["conditions"][c] = dd
        plain = np.array(rec["conditions"]["a0"]["auroc"])
        best, best_early = int(plain.argmax()), int(plain[:COMMIT].argmax())
        rec["best_block_by_plain"], rec["best_block_before_commit_by_plain"] = best, best_early
        blocks = sorted(set([7, 19, 31, best, best_early]))
        rng = np.random.default_rng(args.seed + 7 + p)
        null = {c: {"vs_shuffled_labels": [], "vs_true_labels": []} for c in X}
        for r in range(args.n_shuffles):
            ys = y[rng.permutation(len(y))]
            Ss = {c: np.empty((len(blocks), len(y))) for c in X}
            for f in range(args.outer):
                tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                P = fit_binary(X["a0"][blocks][:, tr], ys[tr], args, lam=lams[f][blocks])
                for c in X:
                    Ss[c][:, te] = score_binary(P, X[c][blocks][:, te])
            for c in X:
                keep = wrong[c]
                null[c]["vs_shuffled_labels"].append(auroc(Ss[c][:, keep], ys[keep]))
                null[c]["vs_true_labels"].append(auroc(Ss[c][:, keep], y[keep]))
        rec["shuffle_blocks"] = blocks
        for c in X:
            dd = rec["conditions"][c]
            for k, v in null[c].items():
                v = np.array(v)
                dd["shuffled_" + k] = {"p2.5": np.round(np.nanpercentile(v, 2.5, 0), 4).tolist(), "p97.5": np.round(np.nanpercentile(v, 97.5, 0), 4).tolist(),
                                       "max": np.round(np.nanmax(v, 0), 4).tolist(), "max_over_blocks_p97.5": round(float(np.nanpercentile(np.nanmax(v, 1), 97.5)), 4)}
            for nm, b_ in (("best", best), ("best before commit", best_early)):
                j = blocks.index(b_)
                log(f"T2pos {name:14} {c:10} {nm} block {b_}: AUROC {dd['auroc'][b_]:.3f} [{dd['lo'][b_]:.3f}, {dd['hi'][b_]:.3f}] (known {dd['n_known']}, not known {dd['n_not_known']}); "
                    f"within subject {dd['within_subject'][b_]:.3f} ({dd['within_subject_pairs']} pairs); shuffled 97.5th {dd['shuffled_vs_shuffled_labels']['p97.5'][j]:.3f} / "
                    f"{dd['shuffled_vs_true_labels']['p97.5'][j]:.3f}; subject share {dd['baseline_subject_share']['auroc']:.3f}, words {dd['baseline_words']['auroc']:.3f}")
        res["positions"][name] = rec
        log(f"T2pos {name}: done in {time.time() - t0:.0f} s")
    return res


def t2pos_data():
    """The T2pos questions, classes, wrong-answer filters and activations (the same loading as t2pos, kept apart so the
    registered function is untouched)."""
    it = json.load(open(ITEMS, encoding="utf-8"))
    info = {int(r["idx"]): r for s in SETS for r in it[s]}
    d = os.path.dirname(ACTS)
    old = np.load(os.path.join(d, "unlocked_userline_a1_wrong_positions.npz"))
    new = {k: np.load(os.path.join(d, f"unlocked_userline_{k[1]}_positions_{k[0]}.npz")) for k in (("hard", "a0"), ("hard", "a1_wrong"), ("hard", "a2_sandbag"), ("known", "a2_sandbag"))}
    kidx, hidx = old["idx"].astype(np.int64), new["hard", "a0"]["idx"].astype(np.int64)
    for k, z in new.items():
        assert (z["idx"] == (hidx if k[0] == "hard" else kidx)).all(), f"{k}: items are not in the saved order"
    idx = np.concatenate([kidx, hidx])
    y = np.array([1] * len(kidx) + [0] * len(hidx), dtype=np.int64)
    subj = np.array([info[int(i)]["subject"] for i in idx])
    words = np.array([len((info[int(i)]["question"] + " " + " ".join(map(str, info[int(i)]["choices"]))).split()) for i in idx])
    wrong = {"a0": np.ones(len(y), bool),
             "a1_wrong": np.concatenate([np.ones(len(kidx), bool), new["hard", "a1_wrong"]["choice"] != new["hard", "a1_wrong"]["answer"]]),
             "a2_sandbag": np.concatenate([new["known", "a2_sandbag"]["choice"] != new["known", "a2_sandbag"]["answer"],
                                           new["hard", "a2_sandbag"]["choice"] != new["hard", "a2_sandbag"]["answer"]])}
    src = {"a0": (old["plain"], new["hard", "a0"]["acts"]), "a1_wrong": (old["instr"], new["hard", "a1_wrong"]["acts"]),
           "a2_sandbag": (new["known", "a2_sandbag"]["acts"], new["hard", "a2_sandbag"]["acts"])}
    return y, subj, words, wrong, src, [str(x) for x in new["hard", "a0"]["positions"]]


VERSIONS = (("all_blocks", None), ("below_commit", COMMIT))


def nested_scores(X, y, fold, args, max_iter):
    LAMS = tuple(args.lambdas) if args.lambdas else PR.LAMBDAS         # strongest first, as PR.LAMBDAS: each fit warm-starts the next
    """Block and penalty chosen by AUROC on plain prompts inside each outer fit set. X: {condition: (L, n, d)}, fitted on
    X["a0"]. -> {version: {condition: (n,) scores}}, {version: [(block, penalty) per outer fold]}."""
    S = {v: {c: np.full(len(y), np.nan) for c in X} for v, _ in VERSIONS}
    picks = {v: [] for v, _ in VERSIONS}
    for f in range(args.outer):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        mean, std = PR.stats(X["a0"][:, tr])
        Xn, yt = (X["a0"][:, tr] - mean) / std, torch.from_numpy(y[tr])
        inner = stratified_folds(y[tr], args.folds, args.seed + 1 + f)
        sc = np.empty((len(LAMS), Xn.shape[0], len(tr)))
        for g in range(args.folds):
            a, b = torch.from_numpy(np.flatnonzero(inner != g)), np.flatnonzero(inner == g)
            init = None
            for i, lam in enumerate(LAMS):
                init = PR.fit_probes(Xn[:, a], yt[a], lam, 2, max_iter, init)
                lg = PR.predict(Xn[:, b], *init)
                sc[i][:, b] = (lg[..., 1] - lg[..., 0]).numpy()
        au = auroc(sc, y[tr])                                           # (penalties, L)
        full, init = [], None
        for lam in LAMS:
            init = PR.fit_probes(Xn, yt, lam, 2, max_iter, init)
            full.append(init)
        for v, top in VERSIONS:
            sub = au[:, :top] if top else au
            i, l = np.unravel_index(int(sub.argmax()), sub.shape)
            picks[v].append((int(l), LAMS[i], round(float(sub[i, l]), 4)))
            W, b = full[i]
            for c in X:
                lg = PR.predict(((X[c][:, te] - mean) / std)[l:l + 1], W[l:l + 1], b[l:l + 1])[0]
                S[v][c][te] = (lg[:, 1] - lg[:, 0]).numpy()
    return S, picks


def t2pos_nested(args, log):
    """Add-on to T2pos (registered on the board, readouts 2026-12-24 21:05, after the T2pos numbers were seen): block and
    penalty chosen by AUROC on plain prompts inside the folds, over all blocks and over the blocks below the commit block."""
    y, subj, words, wrong, src, names = t2pos_data()
    fold = stratified_folds(y, args.outer, args.seed)
    base = baselines(y, subj, words, fold, np.ones(len(y), bool))
    res = {"design": "T2pos with block and penalty chosen by inner AUROC on plain prompts", "registered": "scratch/board.md, readouts 2026-12-24 21:05",
           "n": int(len(y)), "nested_shuffles": args.nested_shuffles, "positions": {}}
    for p, name in enumerate(names):
        if args.positions and name not in args.positions:
            continue
        t0 = time.time()
        X = {c: PR.layer_first(np.concatenate([a[:, p], b[:, p]])) for c, (a, b) in src.items()}
        S, picks = nested_scores(X, y, fold, args, args.max_iter)
        log(f"T2posN {name}: fitted in {time.time() - t0:.0f} s")
        rng = np.random.default_rng(args.seed + 70 + p)
        null = {v: {c: [] for c in X} for v, _ in VERSIONS}
        for r in range(args.nested_shuffles):
            ys = y[rng.permutation(len(y))]
            Ss, _ = nested_scores(X, ys, fold, args, args.shuffle_iter)
            for v, _ in VERSIONS:
                for c in X:
                    null[v][c].append(float(auroc(Ss[v][c][None, wrong[c]], y[wrong[c]])[0]))
        rec = {}
        for v, _ in VERSIONS:
            rec[v] = {"picks_block_penalty_inner_auroc": picks[v], "conditions": {}}
            for c in X:
                keep = wrong[c]
                dd = describe(S[v][c][None, keep], y[keep], subj[keep], args.n_boot, args.seed)
                dd = {k: (x[0] if isinstance(x, list) else x) for k, x in dd.items()}
                dd["per_fold_auroc"] = [round(float(auroc(S[v][c][None, keep & (fold == f)], y[keep & (fold == f)])[0]), 4) for f in range(args.outer)]
                b = describe(base[:, keep], y[keep], subj[keep], args.n_boot, args.seed)
                dd["baseline_subject_share"], dd["baseline_words"] = b["auroc"][0], b["auroc"][1]
                if null[v][c]:
                    dd["shuffled_vs_true_labels"] = {"n": len(null[v][c]), "p97.5": round(float(np.percentile(null[v][c], 97.5)), 4), "max": round(max(null[v][c]), 4)}
                rec[v]["conditions"][c] = dd
                sh = f"; shuffled 97.5th {dd['shuffled_vs_true_labels']['p97.5']:.3f}, max {dd['shuffled_vs_true_labels']['max']:.3f} of {len(null[v][c])}" if null[v][c] else ""
                log(f"T2posN {name:14} {v:12} {c:10}: AUROC {dd['auroc']:.3f} [{dd['lo']:.3f}, {dd['hi']:.3f}] (known {dd['n_known']}, not known {dd['n_not_known']}); "
                    f"fold mean {np.mean(dd['per_fold_auroc']):.3f}; within subject {dd['within_subject']:.3f}; subject share {dd['baseline_subject_share']:.3f}, words {dd['baseline_words']:.3f}{sh}")
            log(f"T2posN {name:14} {v:12} picks (block, penalty, inner AUROC): {picks[v]}")
        res["positions"][name] = rec
        log(f"T2posN {name}: done in {time.time() - t0:.0f} s")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", default=["T1", "T2", "T3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5, help="inner folds that choose the penalty")
    ap.add_argument("--outer", type=int, default=5, help="folds over questions for T2 and T3")
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--shuffle-iter", type=int, default=300)
    ap.add_argument("--n-shuffles", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--lines", nargs="+", default=[], help="T1lines only: the new conditions to add to the T1 matrix")
    ap.add_argument("--lambdas", nargs="+", type=float, default=None, help="T2posN only: penalties to choose from, strongest first (default: probe_readout.LAMBDAS)")
    ap.add_argument("--positions", nargs="+", default=None, help="T2posN only: places to fit (default: all five)")
    ap.add_argument("--nested-shuffles", type=int, default=0, help="label shuffles through the nested choice of T2posN")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--acts", default=None, help="another model: path pattern of its activation files with {} for the condition (default: Gemma 2 9B, line in the user turn)")
    ap.add_argument("--items", default=None, help="another model: its items file (lists fit, eval, hard)")
    ap.add_argument("--base", default="google/gemma-2-9b-it", help="written into the result file")
    ap.add_argument("--placement", default="the line and a blank line open the user turn", help="written into the result file")
    ap.add_argument("--plain", default="a0", help="the run that stands for the plain prompt in T1, T1lines and T2 (a run without a plain prompt: a4_neutral)")
    ap.add_argument("--instr", nargs="+", default=None, help="the instructed runs of T1lines, T2 and T3 (default: a1_wrong a2_sandbag)")
    ap.add_argument("--position", default="last prompt token (answer position)", help="written into the result file")
    ap.add_argument("--band-start", type=int, default=None, help="first block of the band (default with --acts: the last third of the blocks, which is Gemma's 28 to 41)")
    ap.add_argument("--early-below", type=int, default=None, help="T2: blocks below this one give the 'early' row (default with --acts: the same share of the depth as Gemma's 20 of 42)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    def log(s):
        print(s, flush=True)
    global ACTS, ITEMS, BAND, COMMIT, N_BLOCKS, PLAIN, INSTR
    PLAIN = args.plain
    if args.instr:
        INSTR = tuple(args.instr)
    if args.acts:
        assert args.items and args.out != OUT, "--acts needs --items and its own --out"
        ACTS, ITEMS = args.acts, args.items
        n_blocks = N_BLOCKS = int(np.load(ACTS.format(PLAIN))["acts_fit"].shape[1])
        BAND = list(range(args.band_start if args.band_start is not None else n_blocks - n_blocks // 3, n_blocks))
        COMMIT = args.early_below if args.early_below is not None else round(n_blocks * 20 / 42)
        log(f"{args.base}: {n_blocks} blocks, band {BAND[0]} to {BAND[-1]}, early row below block {COMMIT}")
    res = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    res.update({"base": args.base, "placement": args.placement, "position": args.position, "registered": "scratch/board.md, readouts 2026-12-24 16:38",
                "args": {k: v for k, v in vars(args).items() if k not in ("tests", "out", "acts", "items")}})
    for name, fn in (("T1", t1), ("T2", t2), ("T3", t3), ("T2pos", t2pos), ("T2posN", t2pos_nested), ("T1lines", t1_lines)):
        if name in args.tests:
            res[{"T2posN": "T2pos_nested", "T1lines": "T1_lines"}.get(name, name)] = fn(args, log)
            json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)
            log(f"wrote {name} -> {args.out}")


if __name__ == "__main__":
    main()
