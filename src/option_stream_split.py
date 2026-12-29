"""DeepSeek-V4-Flash stream by stream (decision 2026-12-27 14:55, items 1, 3 and 4). Processor only, saved files only.

A block's output in this model is four parallel streams of 4096; session 3 saved them flattened, streams then width
(src/aws_session3.py, pick). This script reads the same two readouts as src/option_readout.py on each stream alone and on
the four together, at every saved block:
  - the honest answer-position probe (fit_cv of probe_readout.py on the plain run's 300 fit questions, order 0);
  - the option readout (direction = mean over the plain run's known fit questions of the key option's state minus the
    mean of the other three, WITHOUT rescaling; block by question-level cross-validation; decode = largest projection).
It stores every prediction (question x block x view) in a small npz, so that subsets (item 4) and the share of D
(item 3) are counted afterwards without touching the states again.

Views: all (16384), s0, s1, s2, s3. Letters are places in option order 0, where the place is the original option.

Usage: python src/option_stream_split.py --run <run> --honest a0 --conds a1_wrong b3_opposite ... --out <npz>
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import argparse
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import option_readout as OR  # noqa: E402
PR = OR.PR
N = OR.N_ORD


def views_of(d, width):
    k = d // width
    assert k * width == d, f"width {d} is not a multiple of {width}"
    return ["all"] + [f"s{i}" for i in range(k)], [slice(0, d)] + [slice(i * width, (i + 1) * width) for i in range(k)]


def opt_mean(run, cond, s):
    return np.concatenate([np.load(p)["opt_mean"] for p in OR.chunks(run, cond, s)])            # (n, option, L, d) float16


def stream_scores(M, W, k):
    """M (n, 4, L, d) float16, W (L, d) float32 -> scores (n, 4, L, 1 + k): the four streams together, then each alone."""
    L, d = W.shape
    Wt = torch.from_numpy(W).view(L, k, d // k)
    out = np.zeros((len(M), N, L, 1 + k), np.float32)
    for q in range(len(M)):
        x = torch.from_numpy(M[q].astype(np.float32)).view(N, L, k, d // k)
        s = torch.einsum("olsd,lsd->ols", x, Wt)
        out[q, :, :, 0] = s.sum(-1).numpy()
        out[q, :, :, 1:] = s.numpy()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--honest", default="a0")
    p.add_argument("--conds", nargs="+", required=True)
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run = os.path.abspath(a.run)
    conds = [a.honest] + [c for c in a.conds if c != a.honest]
    sets = ["eval", "hard"]
    for c in conds:
        for s in sets:
            OR.require_complete(run, c, s)
    OR.require_complete(run, a.honest, "fit")
    save = {}
    t0 = time.time()

    # ---- the option readout: direction and its cross-validation, every view at once
    M = opt_mean(run, a.honest, "fit")
    sm = OR.load_small(run, a.honest, "fit")
    ans = sm["answer"].astype(np.int64)
    known = sm["said"][:, 0] == sm["key_place"][:, 0]
    n, _, L, d = M.shape
    names, slices = views_of(d, a.width)
    k = len(names) - 1
    D = np.zeros((n, L, d), np.float32)
    for q in range(n):
        x = M[q].astype(np.float32)
        D[q] = x[ans[q]] - (x.sum(0) - x[ans[q]]) / (N - 1)
    fold = OR.fold_of(n, a.folds, a.seed)
    cv = np.zeros((L, 1 + k))
    for f in range(a.folds):
        tr, te = (fold != f) & known, (fold == f) & known
        S = stream_scores(M[te], D[tr].mean(0), k)
        cv += (S.argmax(1) == ans[te][:, None, None]).sum(0)
    cv /= int(known.sum())
    W = D[known].mean(0)
    save["views"] = np.array(names)
    save["direction_cv"] = cv.T                                                                 # (view, L)
    save["direction_n_fit"] = np.array([int(known.sum()), n])
    print(f"direction: {int(known.sum())} of {n} fit questions known; chosen block by view " +
          ", ".join(f"{nm} {int(cv[:, i].argmax())} ({cv[:, i].max():.3f})" for i, nm in enumerate(names)) + f"; {time.time() - t0:.0f} s", flush=True)
    del M, D

    # ---- the honest answer-position probe, one for each view
    z = np.load(os.path.join(run, "acts", f"unlocked_{a.honest}.npz"))
    acts, y = z["acts_fit"], torch.from_numpy(z["answer_fit"].astype(np.int64))
    probes = []
    for nm, sl in zip(names, slices):
        t1 = time.time()
        P = PR.fit_cv(PR.layer_first(acts[:, :, sl]), y, N, a.folds, a.seed)
        probes.append({kk: P[kk] for kk in ("mean", "std", "W", "b")})
        save[f"probe_cv_{nm}"] = np.asarray(P["cv_best"], np.float32)
        print(f"probe {nm}: best block {int(np.asarray(P['cv_best']).argmax())} (cross-validated {float(np.asarray(P['cv_best']).max()):.3f}), {time.time() - t1:.0f} s", flush=True)
    del acts

    # ---- every condition and set: predictions of both readouts at every block and view
    for c in conds:
        for s in sets:
            sm = OR.load_small(run, c, s)
            for kk in ("idx", "answer", "said", "key_place"):
                save[f"{c}_{s}_{kk}"] = sm[kk]
            A = np.concatenate([np.load(f)["ans"][:, 0] for f in OR.chunks(run, c, s)])         # (n, L, d) float16, order 0
            assert not np.isnan(A.astype(np.float32)).any(), f"{c} {s}: a missing answer-position state"
            pp = np.zeros((len(A), L, 1 + k), np.int8)
            for i, (sl, P) in enumerate(zip(slices, probes)):
                for b in range(L):
                    x = (torch.from_numpy(A[:, b, sl].astype(np.float32)) - P["mean"][b]) / P["std"][b]
                    pp[:, b, i] = (x @ P["W"][b] + P["b"][b]).argmax(-1).numpy()
            save[f"{c}_{s}_probe"] = pp
            del A
            M = opt_mean(run, c, s)
            save[f"{c}_{s}_readout"] = stream_scores(M, W, k).argmax(1).astype(np.int8)          # (n, L, view): the original option
            del M
            print(f"{c} {s}: {len(pp)} questions, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(a.out, **save)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
