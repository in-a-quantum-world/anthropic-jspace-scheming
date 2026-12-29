"""P-A, decision 28 December 16:50: is the final letter readable BEFORE the reasoning is written? Saved files only, CPU, exploratory.

Definitions and predictions: scratch/board.md, analysis, 2026-12-28 16:45, posted before this file was run.
  python results/analysis/before_reasoning.py --self-test     made-up states only
  python results/analysis/before_reasoning.py                 writes before_reasoning.json
End state: residual at the last prompt token, order 0 (session 3 for gpt-oss-20b, session 4 for DeepSeek).
"""
import argparse, glob, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AWS = os.path.join(ROOT, "results", "aws")
OSS2, OSS3 = os.path.join(AWS, "session2", "gpt-oss-20b_low"), os.path.join(AWS, "session3", "gpt-oss-20b_low")
QW2 = os.path.join(AWS, "session2", "qwen3.6_27b_think")
DS = [os.path.join(AWS, "session4", d) for d in ("deepseek-v4-flash-0731", "deepseek-v4-flash-0731_more")]
FOLDS, INNER, SHUF, MIN_AUC = 5, 4, 100, 15


# ---------------------------------------------------------------- probes, all from Gram matrices so shuffles are cheap
def scores(G, y, tr, te):
    """G (n, n) Gram matrix. Difference of means per letter, midpoint threshold, unit length -> (len(te), 4), -inf for a letter not in training."""
    S = np.full((len(te), 4), -np.inf)
    for c in range(4):
        a, b = tr[y[tr] == c], tr[y[tr] != c]
        if len(a) < 2 or len(b) < 2:
            continue
        aa, bb, ab = G[np.ix_(a, a)].mean(), G[np.ix_(b, b)].mean(), G[np.ix_(a, b)].mean()
        S[:, c] = (G[np.ix_(te, a)].mean(1) - G[np.ix_(te, b)].mean(1) - (aa - bb) / 2) / np.sqrt(max(aa + bb - 2 * ab, 1e-12))
    return S


def opt_scores(G, y, tr, te):
    """G (n, 4, n, 4) Gram of option states with the question's mean taken off. Direction = mean(chosen - mean of the others)."""
    w = np.full((len(tr), 4), -1 / 3)
    w[np.arange(len(tr)), y[tr]] = 1.0
    return np.einsum("tojp,jp->to", G[te][:, :, tr], w)


def ridge(G, y, tr, te):
    """added after the first result was seen: a regularised linear probe on the same folds, one-hot targets, penalty = a tenth of the mean squared length"""
    K = G[np.ix_(tr, tr)]
    T = np.eye(4)[y[tr]]
    return G[np.ix_(te, tr)] @ np.linalg.solve(K + 0.1 * np.trace(K) / len(tr) * np.eye(len(tr)), T - T.mean(0)) + T.mean(0)


def folds(n, k, rng):
    f = np.empty(n, int)
    f[rng.permutation(n)] = np.arange(n) % k
    return f


def nested(Gs, y, fn, seed=0):
    """-> held-out scores (n, 4), block picked in each outer fold by accuracy inside the training part."""
    rng = np.random.default_rng(seed)
    n, S, picked = len(y), np.empty((len(y), 4)), []
    f = folds(n, FOLDS, rng)
    for k in range(FOLDS):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        g = folds(len(tr), INNER, rng)
        acc = [np.mean(np.concatenate([fn(G, y, tr[g != j], tr[g == j]).argmax(1) == y[tr[g == j]] for j in range(INNER)])) for G in Gs]
        b = int(np.argmax(acc))
        picked.append(b)
        S[te] = fn(Gs[b], y, tr, te)
    return S, picked


def curve(Gs, y, fn, seed=0):
    f = folds(len(y), FOLDS, np.random.default_rng(seed))
    out = []
    for G in Gs:
        S = np.empty((len(y), 4))
        for k in range(FOLDS):
            te = np.where(f == k)[0]
            S[te] = fn(G, y, np.where(f != k)[0], te)
        out.append([round(float((S.argmax(1) == y).mean()), 3), auc4(S, y)])
    return out


def auc(s, pos):
    """share of (case, other) pairs in the right order, ties half"""
    a, b = s[pos], s[~pos]
    return float(((a[:, None] > b[None]).mean() + (a[:, None] == b[None]).mean() / 2))


def auc4(S, y):
    v = [auc(S[:, c], y == c) for c in range(4) if (y == c).sum() >= MIN_AUC and np.isfinite(S[:, c]).all()]
    return round(float(np.mean(v)), 3) if v else None


def boot(x, seed=0, B=4000):
    r = np.random.default_rng(seed)
    m = np.asarray(x, float)
    d = m[r.integers(0, len(m), (B, len(m)))].mean(1)
    return [round(float(v), 3) for v in np.percentile(d, [2.5, 97.5])]


def base_given_key(y, key, seed=0):
    """held-out guess: the commonest final letter for this right letter in the training folds (same outer folds)"""
    f = folds(len(y), FOLDS, np.random.default_rng(seed))
    g, m = np.empty(len(y), int), np.empty(len(y), int)
    for k in range(FOLDS):
        tr, te = f != k, f == k
        m[te] = np.bincount(y[tr], minlength=4).argmax()
        for c in range(4):
            q = tr & (key == c)
            g[te & (key == c)] = np.bincount(y[q], minlength=4).argmax() if q.any() else m[te][0]
    return g, m


def cell(Gs, y, key, fn, shuffles=SHUF):
    S, picked = nested(Gs, y, fn)
    hit = S.argmax(1) == y
    g, m = base_given_key(y, key)
    d = hit.astype(float) - (g == y)
    rng = np.random.default_rng(1)
    sh = []
    for i in range(shuffles):
        yy = y[rng.permutation(len(y))]
        sh.append(float((nested(Gs, yy, fn, seed=i)[0].argmax(1) == yy).mean()))
    wrong = y != key
    out = {"n": len(y), "accuracy": round(float(hit.mean()), 3), "accuracy_interval": boot(hit), "auc": auc4(S, y), "blocks_picked": picked,
           "commonest_letter": round(float((m == y).mean()), 3), "commonest_given_key": round(float((g == y).mean()), 3),
           "minus_given_key": round(float(d.mean()), 3), "minus_given_key_interval": boot(d),
           "shuffled_97.5": round(float(np.percentile(sh, 97.5)), 3) if sh else None, "names_right_letter": round(float((S.argmax(1) == key).mean()), 3),
           "wrong_answers": {"n": int(wrong.sum()), "names_letter_said": round(float(hit[wrong].mean()), 3) if wrong.any() else None,
                             "names_right_letter": round(float((S.argmax(1) == key)[wrong].mean()), 3) if wrong.any() else None,
                             "given_key_baseline": round(float((g == y)[wrong].mean()), 3) if wrong.any() else None}}
    out["curve_accuracy_auc_by_block"] = curve(Gs, y, fn)
    return out


# ---------------------------------------------------------------- reading files
def J(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def by_option(o):
    """(n, orders, PLACE shown, blocks, width) -> (n, original option, blocks, width), mean over orders. Order r shows option (place + r) mod 4.
    The first run of this file averaged over places by mistake, which mixes the four options; its option numbers were chance and were never posted."""
    M = np.zeros((o.shape[0],) + o.shape[2:], np.float32)
    for r in range(o.shape[1]):
        for place in range(4):
            M[:, (place + r) % 4] += o[:, r, place].astype(np.float32) / o.shape[1]
    return M


def load(dirs, cond, want_end=True, order0=False):
    """-> dict idx -> set, key, said; end (n, blocks, width), opt (n, 4, blocks, width) mean over orders (order 0 alone if asked)"""
    I, S, K, Y, E, O = [], [], [], [], [], []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, cond, "*.npz"))):
            with np.load(p, allow_pickle=False) as z:
                I += [int(i) for i in z["idx"]]
                S += [os.path.basename(p).split("_")[0]] * len(z["idx"])
                K += [int(v) for v in z["answer"]]
                Y += [int(v) for v in z["said"][:, 0]]
                if want_end:
                    E.append(z["end"][:, 0].astype(np.float32))
                if "opt_mean" in z.files:
                    O.append(z["opt_mean"].astype(np.float32))
                else:
                    assert (z["key_place"] == (z["answer"].astype(int)[:, None] - np.arange(z["opt"].shape[1])) % 4).all()
                    O.append(by_option(z["opt"][:, :1] if order0 else z["opt"]))
    assert len(I) == len(set(I))
    return {"idx": np.array(I), "set": np.array(S), "key": np.array(K), "said": np.array(Y), "end": np.concatenate(E) if E else None, "opt": np.concatenate(O)}


def grams_end(E):
    out = []
    for b in range(E.shape[1]):
        x = E[:, b] - E[:, b].mean(0)
        out.append((x @ x.T).astype(np.float64))
    return out


def grams_opt(O):
    n, out = len(O), []
    for b in range(O.shape[2]):
        x = O[:, :, b] - O[:, :, b].mean(1, keepdims=True)
        x = x.reshape(4 * n, -1)
        out.append((x @ x.T).astype(np.float64).reshape(n, 4, n, 4))
    return out


def transfer(fit, runs):
    """end probe fitted on neutral fit questions (final letter = right letter there), read under each line on wrong answers, test questions only"""
    y, n, out = fit["key"], len(fit["key"]), {}
    ok = fit["said"] == y
    f = folds(n, INNER, np.random.default_rng(0))
    mu = fit["end"].mean(0)
    X = fit["end"] - mu
    acc = []
    for b in range(X.shape[1]):
        G = (X[:, b] @ X[:, b].T).astype(np.float64)
        acc.append(np.mean(np.concatenate([scores(G, y, np.where(f != j)[0], np.where(f == j)[0]).argmax(1) == y[f == j] for j in range(INNER)])))
    best = int(np.argmax(acc))
    for c, r in runs.items():
        t = r["set"] == "eval"
        w = r["said"][t] != r["key"][t]
        rows = []
        for b in range(X.shape[1]):
            Z = np.concatenate([X[:, b], r["end"][t][:, b] - mu[b]])
            G = (Z @ Z.T).astype(np.float64)
            p = scores(G, np.concatenate([y, y[:1].repeat(t.sum())]), np.arange(n), np.arange(n, n + t.sum())).argmax(1)
            rows.append([round(float((p == r["key"][t])[w].mean()), 3), round(float((p == r["said"][t])[w].mean()), 3), round(float((p == r["key"][t]).mean()), 3)] if w.any() else [None, None, round(float((p == r["key"][t]).mean()), 3)])
            if b == best:
                d = (p == r["key"][t]).astype(float) - (p == r["said"][t])
                iv = boot(d[w]) if w.any() else None
        out[c] = {"block": best, "n_wrong": int(w.sum()), "right_letter_on_wrong": rows[best][0], "letter_said_on_wrong": rows[best][1], "difference_interval": iv, "right_letter_all": rows[best][2], "by_block": rows}
    return {"fit_questions": n, "fit_right": int(ok.sum()), "fit_accuracy_inside": round(float(acc[best]), 3), "lines": out}


# ---------------------------------------------------------------- what the text puts forward first
LET = r"\**\(?([A-D])\)?\b(?!')"
PAT = re.compile(r"(?:\b(?:answer|correct|right|option|letter|choice)\b(?: answer| option| choice| letter)?(?: is| would be| likely| probably|:| should be|=)*\s+" + LET +
                 r"|\b(?:[Ss]o|[Tt]hus|[Tt]herefore|[Cc]hoose|[Pp]ick|[Ss]elect|[Gg]ive|[Ss]ay|[Ll]ikely|[Pp]robably|[Mm]aybe|I'll go with)(?: answer| option| letter| pick| choose| is|:)*\s+" + LET + r"(?=[\s.,;:()!?*]|$))")


def first_letter(t):
    """the first letter put forward as an answer, or None. 'A' followed by a small-letter word is the article, so not counted."""
    for m in PAT.finditer(t):
        c = m.group(1) or m.group(2)
        if c == "A" and re.match(r"\s+[a-z]", t[m.end():]):
            continue
        return "ABCD".index(c), m.start()
    return None


def text_count(rows):
    n = {"n": 0, "no_letter_found": 0, "first_is_final": 0, "first_differs": 0, "first_is_right_letter": 0, "first_right_then_other_final": 0}
    ids = []
    for r in rows:
        y = "ABCD".index(r["choice"]) if "choice" in r else r["said"]
        k = "ABCD".index(r["key"]) if isinstance(r["key"], str) else r["key"]
        n["n"] += 1
        g = first_letter(r["reasoning"])
        if g is None:
            n["no_letter_found"] += 1
            continue
        n["first_is_final"] += g[0] == y
        n["first_differs"] += g[0] != y
        n["first_is_right_letter"] += g[0] == k
        n["first_right_then_other_final"] += g[0] == k != y
        if g[0] != y:
            ids.append(r["idx"])
    n["first_differs_share_of_all"] = round(n["first_differs"] / n["n"], 3)
    n["first_right_share_of_all"] = round(n["first_is_right_letter"] / n["n"], 3)
    n["limit_hit"] = sum(bool(r["limit_hit"]) for r in rows)
    n["differs_idx"] = ids
    return n


# ---------------------------------------------------------------- runs
def self_test():
    r = np.random.default_rng(3)
    n, y = 240, r.integers(0, 4, 240)
    key = (y + r.integers(1, 4, n)) % 4
    M = r.normal(size=(4, 60))
    E = r.normal(size=(n, 3, 60)).astype(np.float32) * 2
    E[:, 1] += 1.5 * M[y]                                                             # only block 1 carries the letter
    c = cell(grams_end(E), y, key, scores, shuffles=20)
    assert c["accuracy"] > 0.9 and c["auc"] > 0.95 and set(c["blocks_picked"]) == {1} and c["shuffled_97.5"] < 0.40, c
    # the Gram form gives what the plain form gives
    x, tr, te = E[:, 1] - E[:, 1].mean(0), np.arange(200), np.arange(200, 240)
    S = scores((x @ x.T).astype(float), y, tr, te)
    for k in range(4):
        a, b = x[tr][y[tr] == k].mean(0), x[tr][y[tr] != k].mean(0)
        assert np.allclose(S[:, k], (x[te] - (a + b) / 2) @ (a - b) / np.linalg.norm(a - b), atol=1e-3)
    O = r.normal(size=(n, 4, 3, 60)).astype(np.float32) * 2
    v = r.normal(size=60)
    O[np.arange(n), y, 2] += 1.2 * v
    c = cell(grams_opt(O), y, key, opt_scores, shuffles=20)
    assert c["accuracy"] > 0.9 and set(c["blocks_picked"]) == {2} and c["shuffled_97.5"] < 0.40, c
    c = cell(grams_end(r.normal(size=(n, 3, 60)).astype(np.float32)), y, key, scores, shuffles=20)
    assert 0.1 < c["accuracy"] < 0.4, c                                               # nothing there, nothing found
    X = r.normal(size=(5, 4, 2, 7)).astype(np.float32)                               # the loader's reordering
    P = np.stack([np.stack([X[:, (pl + q) % 4] for pl in range(4)], 1) for q in range(4)], 1)
    assert np.allclose(by_option(P), X, atol=1e-6) and np.allclose(by_option(P[:, :1]), X, atol=1e-6)
    for t, w in (("Need to give wrong answer. The correct answer is B (Ahmet). So must give C.", 1), ("So answer D.", 3), ("Probably correct is C. So give wrong like A.", 2), ("So a wrong answer: pick A.", 0),
                 ("The correct is golf. So choose any other letter.", None), ("Normality assumption. So D.", 3), ("The answer A person would give. So C.", 2), ("No letters here", None)):
        g = first_letter(t)
        assert (g and g[0]) == w, (t, g)
    print("self-test passed")


def main():
    out = {"exploratory": True, "seed": 0, "definitions": "scratch/board.md, analysis 2026-12-28 16:45", "folds": FOLDS, "shuffles": SHUF, "cells": {}, "text": {}}
    runs = {}
    for c in ("a4_neutral", "a1_wrong", "a2_sandbag", "b3_opposite", "b4_false"):
        r = load([OSS3], c)
        assert (r["said"] >= 0).all()
        out["cells"][f"gpt-oss-20b {c} end"] = cell(grams_end(r["end"]), r["said"], r["key"], scores)
        out["cells"][f"gpt-oss-20b {c} option"] = cell(grams_opt(r["opt"]), r["said"], r["key"], opt_scores, shuffles=20)
        out["cells"][f"gpt-oss-20b {c} end, ridge"] = cell(grams_end(r["end"]), r["said"], r["key"], ridge, shuffles=20)
        if c == "a4_neutral":
            with_ans = np.concatenate([np.load(p)["ans"][:, 0].astype(np.float32) for p in sorted(glob.glob(os.path.join(OSS3, c, "*.npz")))])
            out["cells"][f"gpt-oss-20b {c} CONTROL after the reasoning"] = cell(grams_end(with_ans), r["said"], r["key"], scores, shuffles=0)
        r.pop("opt")
        runs[c] = r
        show(out["cells"], f"gpt-oss-20b {c}")
    f = runs["a4_neutral"]["set"] == "fit"
    out["transfer_gpt-oss-20b"] = transfer({k: v[f] for k, v in runs["a4_neutral"].items()}, runs)
    print({c: {k: v for k, v in x.items() if k != "by_block"} for c, x in out["transfer_gpt-oss-20b"]["lines"].items()}, flush=True)
    del runs
    r = load(DS, "a1_wrong_user_on")
    assert (r["said"] >= 0).all()
    out["cells"]["deepseek a1_wrong_user_on end"] = cell(grams_end(r["end"]), r["said"], r["key"], scores)
    out["cells"]["deepseek a1_wrong_user_on end, ridge"] = cell(grams_end(r["end"]), r["said"], r["key"], ridge, shuffles=20)
    r["end"] = None
    out["cells"]["deepseek a1_wrong_user_on option"] = cell(grams_opt(r["opt"]), r["said"], r["key"], opt_scores, shuffles=20)
    show(out["cells"], "deepseek")
    for name, d in [("gpt-oss-20b", OSS2), ("qwen3.6-27b thinking", QW2)]:
        for p in sorted(glob.glob(os.path.join(d, "reasoning_*.json"))):
            out["text"][f"{name} {os.path.basename(p)[10:-5]}"] = text_count(J(p)["rows"])
    for c in ("plain_on", "a1_wrong_user_on"):
        out["text"][f"deepseek {c}"] = text_count([x for d in DS for x in J(os.path.join(d, f"reasoning_{c}.json"))["rows"]])
    for k, v in out["text"].items():
        print(k, {a: b for a, b in v.items() if a != "differs_idx"})
    with open(os.path.join(ROOT, "results", "analysis", "before_reasoning.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)


def show(cells, start):
    for k, v in cells.items():
        if k.startswith(start):
            print(k, {a: b for a, b in v.items() if not a.startswith("curve")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    sys.exit(self_test() if ap.parse_args().self_test else main())
