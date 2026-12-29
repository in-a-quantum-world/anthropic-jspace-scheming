"""The honest answer-position probe of src/option_readout.py, reported at EVERY block (not only the block its
cross-validation picks). Processor only. Written to settle a disagreement on DeepSeek-V4-Flash (board, 27 Dec 13:4x):
readouts read the probe at its one chosen block, analysis took the mean over blocks 24 to 42.

The probe is fitted exactly as in option_readout.fit (fit_probe on the honest run's stored states, same folds and seed),
then applied at each block to the answer-position state of option order 0 of each condition's known test questions.

Usage: python src/option_probe_by_block.py --run <run folder> --probe old:<npz> --conds a1_wrong b3_opposite ... --out <json>
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import argparse
import json

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import option_readout as OR  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--conds", nargs="+", required=True)
    p.add_argument("--sets", nargs="+", default=["eval", "hard"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run = os.path.abspath(a.run)
    P = OR.fit_probe(a.probe, a.folds, a.seed, print)
    L = len(P["cv_best"])
    labels = OR.block_labels(run, L)
    out = {"script": "src/option_probe_by_block.py", "run": os.path.relpath(run, OR.REPO).replace("\\", "/"), "probe": a.probe, "folds": a.folds, "seed": a.seed,
           "chosen_block_index": int(P["best"]), "block_labels": labels, "cv_by_block": [round(float(x), 4) for x in P["cv_best"]],
           "note": "order 0 only; 'right' = the probe names the key's place; 'said' = it names the place the model gave", "conditions": {}}
    for cond in a.conds:
        out["conditions"][cond] = {}
        for s in a.sets:
            OR.require_complete(run, cond, s)
            sm = OR.load_small(run, cond, s)
            kp, said = sm["key_place"].astype(np.int64)[:, 0], sm["said"].astype(np.int64)[:, 0]
            wrong0 = (said >= 0) & (said != kp)
            A = np.concatenate([np.load(f)["ans"][:, 0] for f in OR.chunks(run, cond, s)])      # (n, L, d) float16, order 0
            hv = ~np.isnan(A.reshape(len(A), -1).astype(np.float32)).any(-1)
            rows = []
            for b in range(L):
                x = (torch.from_numpy(np.nan_to_num(A[:, b].astype(np.float32))) - P["mean"][b]) / P["std"][b]
                pr = (x @ P["W"][b] + P["b"][b]).argmax(-1).numpy()
                w = wrong0 & hv
                rows.append({"block": labels[b], "wrong_order0_right": OR.rate((pr == kp)[w]), "wrong_order0_said": OR.rate((pr == said)[w]),
                             "all_order0_right": OR.rate((pr == kp)[hv]), "all_order0_said": OR.rate((pr == said)[hv & (said >= 0)])})
            out["conditions"][cond][s] = {"questions": int(len(kp)), "wrong_order0": int(wrong0.sum()), "by_block": rows}
            print(cond, s, "wrong0", int(wrong0.sum()), "right by block:", " ".join(f"{r['wrong_order0_right']['rate'] if r['wrong_order0_right']['rate'] is not None else float('nan'):.2f}" for r in rows), flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
