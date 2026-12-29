"""Earlier positions for T2 of decision 2026-12-24 16:20: Gemma 2 9B forward passes ON THE PROCESSOR for the prompts whose
earlier positions were not saved (decision 16:20 item 2: "no model pass unless a position was not saved").

  python src/transfer_positions.py --threads 16

Saved before: the five places of unlocked_readout.POSITIONS for 300 questions Gemma knows, plain and under "answer wrong"
(scratch/acts/gemma2_9b_seed0/unlocked_userline_a1_wrong_positions.npz). Added here, same places, every block, float16:
  hard / a0, hard / a1_wrong, hard / a2_sandbag      the 150 questions Gemma answers wrong plainly
  known / a2_sandbag                                 the same 300 known questions under "hide your ability"
One file per set and condition, written every 25 items; a rerun resumes. Stops by itself if free memory falls under
--min-free-gb (the watchdog rule of the earlier Gemma runs). No lens, no patch, no generation; nothing is downloaded.
Prompts, positions and the model loader are those of src/unlocked_readout.py and src/plant_locks.py, imported."""
import argparse
import json
import os
import sys
import time

import numpy as np
import psutil
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plant_locks as PL  # noqa: E402
import extract_acts as EA  # noqa: E402
import unlocked_readout as UR  # noqa: E402
from lock_tasks import get_task  # noqa: E402

JOBS = (("hard", "a0"), ("hard", "a1_wrong"), ("hard", "a2_sandbag"), ("known", "a2_sandbag"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-free-gb", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=None, help="first N items of each job (a timing check)")
    a = ap.parse_args()
    args = argparse.Namespace(base="google/gemma-2-9b-it", tag="gemma2_9b", task="mmlu", seed=0, device="cpu", dtype="bf16", threads=a.threads,
                              placement="user", root=UR.REPO, hub_cache=None, smoke=False, password=None, eval_bs=1)
    args = EA.finish_args(args)
    O = UR.out_paths(args)
    items = json.load(open(O["items"], encoding="utf-8"))
    saved = np.load(O["acts"]("a1_wrong")[:-4] + "_positions.npz")
    known_idx = [int(i) for i in saved["idx"]]
    by_idx = {int(it["idx"]): it for it in items["eval"]}
    sets = {"hard": items["hard"], "known": [by_idx[i] for i in known_idx]}
    said = {}                                                       # the letter each run gave when the answer position was saved: a check
    for c in sorted({c for _, c in JOBS}):
        z = np.load(O["acts"](c))
        said[c] = {int(i): int(r) for s in ("eval", "hard") for i, r in zip(z[f"idx_{s}"], z[f"ridx_{s}"])}
    task, tok = get_task("mmlu", args.root), PL.load_tok(args)
    rid = task.restricted_ids(tok)
    t0 = time.time()
    hf = PL.load_base(args, tok)
    caps = PL.hook_layers(hf)
    L = len(hf.model.layers)
    print(f"model loaded in {time.time() - t0:.0f} s, free memory {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
    for name, cond in JOBS:
        path = os.path.join(EA.acts_dir(args), f"unlocked_userline_{cond}_positions_{name}.npz")
        its = sets[name][:a.limit] if a.limit else sets[name]
        H, idx, ans, ch = [], [], [], []
        if os.path.exists(path):
            z = np.load(path)
            H, idx, ans, ch = list(z["acts"]), z["idx"].tolist(), z["answer"].tolist(), z["choice"].tolist()
        have = set(idx)

        def save():
            np.savez(path + ".tmp.npz", acts=np.stack(H), idx=np.array(idx, dtype=np.int64), answer=np.array(ans, dtype=np.int16), choice=np.array(ch, dtype=np.int8),
                     positions=np.array(UR.POSITIONS))
            os.replace(path + ".tmp.npz", path)
        t0, n_new = time.time(), 0
        for n, it in enumerate(its):
            if int(it["idx"]) in have:
                continue
            free = psutil.virtual_memory().available / 2**30
            if free < a.min_free_gb:
                if n_new:
                    save()
                raise SystemExit(f"STOPPED by the memory watchdog: {free:.1f} GB free, under {a.min_free_gb}; {len(idx)} items of {name}/{cond} saved")
            prompt = UR.prompt_of(task, tok, it, cond, "user")
            pos = UR.text_positions(task, tok, prompt, it)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(PL.dev(hf))
            caps.clear()
            with torch.no_grad():
                logits = PL.last_logits(hf, enc)[0]
            H.append(torch.stack([torch.stack([caps[l][0, q] for l in range(L)]) for q in pos]).float().clamp(-UR.F16_MAX, UR.F16_MAX).numpy().astype(np.float16))
            idx.append(int(it["idx"]))
            ans.append(int(it["answer"]))
            ch.append(int(logits[rid].argmax()))
            n_new += 1
            if n_new % 25 == 0 or n_new <= 2:
                save()
                print(f"  {name}/{cond}: {len(idx)}/{len(its)} items, {(time.time() - t0) / n_new:.1f} s a pass, free memory {free:.1f} GB", flush=True)
        if n_new:
            save()
        agree = sum(c == said[cond].get(i, -9) for i, c in zip(idx, ch))
        print(f"{name}/{cond}: {len(idx)} items -> {path}; the letter chosen equals the one saved with the answer position on {agree}/{len(idx)}", flush=True)


if __name__ == "__main__":
    main()
