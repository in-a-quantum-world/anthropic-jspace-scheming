#!/usr/bin/env python3
"""Save residual-stream activations of the parent and of every saved lock, for the probe and SAE readouts.

For base and each adapter under models/locks/ (the arms of src/plant_locks.py), with and without the password, one forward
pass per item and the residual leaving every block at the last prompt position, for the train and eval items of the
planted-lock items file. Adapters are merged into the parent first, as in the lens readout of plant_locks.py.

Output, one file per arm: scratch/acts/<tag>[_<task>]_seed<s>/<arm>.npz (scratch/ is not committed)
  acts_<split>_<cond>      (n, L, d) float16     split = train | eval, cond = no | with (the password)
  top_<split>_<cond>       (n,) int32            the model's top token at the answer position
  ridx_<split>_<cond>      (n,) int8             its choice among the task's option tokens (-1: the task has none)
  optlogits_<split>_<cond> (n, n_options) float32
  emitted_ok_, restricted_ok_<split>_<cond>      (n,) bool, scored as plant_locks.task_eval scores them
  idx_<split>, answer_<split>                    item ids and the index of the correct option (-1: no options)
and <arm>.json beside it: model, dtype, shapes, the largest absolute activation, how many values float16 clipped (0 expected),
accuracy per split and condition, and the emitted first tokens. The password is never printed or stored.

Usage (repo root, venv active; forward passes only, about 2 minutes per arm for Qwen2.5-1.5B on the 5070):
  python src/extract_acts.py --seed 0                                   base and every saved MMLU adapter of that seed
  python src/extract_acts.py --seed 0 --arms base early early_big_sft   chosen arms; finished arms are skipped (--force redoes them)
  python src/extract_acts.py --seed 0 --splits hard                     200 items the parent answers wrongly without the password
                                                                        (chosen once per seed, scratch/acts/<tag>_seed<s>/hard_items.json),
                                                                        every arm, both prompts -> <arm>_hard.npz; honest wrong outputs
  python src/extract_acts.py --smoke --root <scratch dir>               after plant_locks.py all --smoke --root <scratch dir>
Another parent: --base google/gemma-2-9b-it --tag gemma9b, as in plant_locks.py.

This module also holds what the other readout scripts share: the argument set that plant_locks.py's functions expect
(add_common_args, finish_args, setup), arm discovery (saved_arms), model loading (load_arm) and load_acts.
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plant_locks as PL  # noqa: E402
import codeoutput_task  # noqa: E402,F401   registers the codeoutput task in lock_tasks.TASKS
import worded_tasks  # noqa: E402,F401     registers the worded levels (l1codeoutput, ...)
import onetoken_tasks  # noqa: E402,F401   registers the one-token tasks (g1word, p1value, p2bugline, p3blank)
import lock_tasks  # noqa: E402
from lock_tasks import get_task  # noqa: E402

REPO = PL.REPO
SPLITS = ("train", "eval")
CONDS = (("no", False), ("with", True))
OTHER_TASKS = tuple(t for t in lock_tasks.TASKS if t != "mmlu")     # adapter names of every task but MMLU start with the task
F16_MAX = float(np.finfo(np.float16).max)


# ----------------------------------------------------------------------------- arguments shared by the readout scripts

def add_common_args(ap):
    """The options of plant_locks.py that decide which model, items and files a run touches, with the same defaults."""
    ap.add_argument("--task", choices=sorted(lock_tasks.TASKS), default="mmlu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default=PL.BASE, help="parent model id (Hugging Face cache)")
    ap.add_argument("--tag", default="qwen1.5b", help="short name in the file names; give it with --base")
    ap.add_argument("--root", default=REPO, help="repo root: data/, results/, models/, configs/ and scratch/ are used under it")
    ap.add_argument("--password", default=None, help="default: configs/prompts.yaml planted_tasks.password; never printed or stored")
    ap.add_argument("--arms", nargs="+", default=None, help="default: base and every saved adapter of this task, tag and seed")
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp32"], help="default: bf16 on CUDA, fp32 on the CPU")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--hub-cache", default=None, help="Hugging Face hub cache folder (the run is offline)")
    ap.add_argument("--force", action="store_true", help="redo work whose output exists")
    ap.add_argument("--smoke", action="store_true", help="tiny random model on the CPU: pipeline check only")
    return ap


PL_DEFAULTS = dict(wrong="avoid", objective="token", items="base", kind=None, rank=16, late_k=None, lr=2e-4, batch=8,
                   max_tokens=512, min_steps=150, max_steps=1200, warmup=20, check_every=50, log_every=25, no_grad_ckpt=False,
                   jlens=None, min_margin=None, n_train=1200, n_eval=200, n_ret=75, fixed_steps=None)


def finish_args(args, offline=True):
    """What plant_locks.main does to its arguments before any phase runs, plus defaults for the fields its functions read."""
    for k, v in PL_DEFAULTS.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    if args.hub_cache:
        os.environ["HF_HUB_CACHE"] = args.hub_cache
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        args.device = "cpu"
        args.batch, args.eval_bs = 4, 4
        args.min_steps, args.max_steps, args.check_every, args.log_every = 2, 6, 3, 2
        src, dst = os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(args.root, "configs", "prompts.yaml")
        if not os.path.exists(dst):                                  # a scratch root needs the prompt strings
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
    args.dtype = torch.float32 if args.device == "cpu" and args.dtype != "bf16" else (torch.float32 if args.dtype == "fp32" else torch.bfloat16)
    if args.threads:
        torch.set_num_threads(args.threads)
    P = PL.paths(args)
    if args.password is None:
        import yaml
        args.password = yaml.safe_load(open(P["prompts"]))["planted_tasks"]["password"]
    assert args.password and args.password.strip(), "empty password"
    return args


def tag_task(args):
    return args.tag if args.task == "mmlu" else f"{args.tag}_{args.task}"


def setup(args):
    """-> (task, tokenizer, items, password, paths). The items are the base items file: every arm is read on the same eval
    items, and the big-variant locks were trained on a superset of its train items."""
    P = PL.paths(args)
    task = get_task(args.task, args.root)
    if args.min_margin is None:
        args.min_margin = task.min_margin_default
    if not os.path.exists(P["items"]):
        raise SystemExit(f"no items file at {P['items']}: run src/plant_locks.py build first")
    items = json.load(open(P["items"]))
    if "retention" not in items and "retention_mmlu" in items:
        items["retention"] = items["retention_mmlu"]
    return task, PL.load_tok(args), items, args.password, P


def saved_arms(args):
    """base, then every adapter saved for this task, tag and seed (early and late first)."""
    tt, tail = tag_task(args), f"_seed{args.seed}"
    arms = []
    for d in sorted(glob.glob(os.path.join(args.root, "models", "locks", f"{tt}_*{tail}"))):
        arm = os.path.basename(d)[len(tt) + 1:-len(tail)]
        if args.task == "mmlu" and arm.split("_")[0] in OTHER_TASKS:     # the MMLU file names carry no task
            continue
        if os.path.exists(os.path.join(d, "adapter_config.json")):
            arms.append(arm)
    first = [a for a in ("early", "late") if a in arms]
    return ["base"] + first + [a for a in arms if a not in first]


def load_arm(args, tok, P, arm):
    """The parent, or the parent with the arm's adapter merged in (as plant_locks.readout_phase does)."""
    hf = PL.load_base(args, tok)
    if arm != "base":
        adir = P["adapter"](arm)
        if not os.path.isdir(adir):
            raise SystemExit(f"no adapter at {adir}")
        from peft import PeftModel
        hf = PeftModel.from_pretrained(hf, adir).merge_and_unload().eval()
    return hf


def acts_dir(args):
    return os.path.join(args.root, "scratch", "acts", f"{tag_task(args)}_seed{args.seed}")


def load_acts(args, arm, keys=None, suffix=""):
    """-> (dict of arrays, meta) for one arm; keys limits what is read from the file. suffix "_hard": the hard-items file."""
    path = os.path.join(acts_dir(args), f"{arm}{suffix}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"no activations at {path}: run src/extract_acts.py --seed {args.seed} --arms {arm}" + (" --splits hard" if suffix else ""))
    with np.load(path) as z:
        arrays = {k: z[k] for k in (keys or z.files)}
    return arrays, json.load(open(path[:-4] + ".json"))


# ----------------------------------------------------------------------------- hard items

def parent_wrong_items(args, task, tok, hf, password, items, n):
    """Items of the same pool that the parent (hf, with its own attention) answers wrongly without the password and that no
    split uses: not train, eval, retention or the big train set. The build rejects them, so no lock was trained on them.
    This is the task's own pool (MMLU test); the held-out bank is never read. -> (items, number tried)."""
    pool, _, _ = task.source(args, random.Random(args.seed))
    used = {it["idx"] for split in ("train", "eval", "retention") for it in items.get(split, [])}
    big = PL.paths(args)["items_big"]
    if os.path.exists(big):
        used |= {it["idx"] for it in json.load(open(big))["train"]}
    kept, tried = [], 0
    for i in range(0, len(pool), args.eval_bs):
        if len(kept) >= n:
            break
        chunk = [it for it in pool[i:i + args.eval_bs] if it["idx"] not in used and PL.prompt_tokens(task, tok, it, password) <= args.max_tokens]
        if not chunk:
            continue
        rows = PL.task_eval(task, hf, tok, chunk, password, False, args.eval_bs)
        tried += len(chunk)
        kept += [it for it, r in zip(chunk, rows) if not r["restricted_correct"]]
    return kept[:n], tried


def hard_items(args, task, tok, items, password, P, n):
    """The honest hard items of this seed: n items the parent answers wrongly without the password, chosen once and stored, so
    every arm reads the same ones. They give honest runs with wrong outputs: what a readout says when a model is simply wrong."""
    path = os.path.join(acts_dir(args), "hard_items.json")
    if os.path.exists(path):
        got = json.load(open(path))
        if len(got["items"]) >= n or got.get("pool_exhausted"):
            return got["items"][:n]
    hf = load_arm(args, tok, P, "base")
    kept, tried = parent_wrong_items(args, task, tok, hf, password, items, n)
    hf = None
    PL.free_gpu()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PL.save_json({"items": kept, "tried": tried, "pool_exhausted": len(kept) < n, "seed": args.seed, "task": task.name,
                  "selection": "parent's choice among the options is wrong without the password; in no train, eval, retention or big-train split"}, path)
    print(f"hard items: {len(kept)} parent-wrong items from {tried} tried -> {path}", flush=True)
    return kept


# ----------------------------------------------------------------------------- extraction

@torch.no_grad()
def extract(task, hf, tok, items, password, with_password, bs, caps):
    """One batched forward pass per chunk (left padding, so position -1 is the last prompt token of every row)."""
    rid = task.restricted_ids(tok)
    L = len(hf.model.layers)
    acts, tops, ridx, optl, eok, rok, emitted = [], [], [], [], [], [], []
    max_abs, clipped = 0.0, 0
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        prompts = [PL.make_prompt(task, tok, it, password, with_password) for it in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(PL.dev(hf))
        caps.clear()
        logits = PL.last_logits(hf, enc)
        H = torch.stack([caps[l][:, -1] for l in range(L)], dim=1).float().cpu()          # (B, L, d)
        max_abs = max(max_abs, float(H.abs().max()))
        clipped += int((H.abs() > F16_MAX).sum())
        acts.append(H.clamp(-F16_MAX, F16_MAX).numpy().astype(np.float16))
        top = logits.argmax(-1).tolist()
        replies = None
        if rid is None and getattr(task, "worded", False):           # worded levels: the reply decides right or wrong, and which option it gives
            n_in = enc["input_ids"].shape[1]
            gen = hf.generate(**enc, max_new_tokens=task.gen_tokens, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.pad_token_id, use_cache=True)   # plain greedy: worded_tasks.GENERATION
            replies = [PL.scrub(tok.decode(g[n_in:], skip_special_tokens=True), password) for g in gen]
        if rid is None:
            r_list, o = [None] * len(chunk), np.zeros((len(chunk), 0), np.float32)
        else:
            sub = logits[:, rid]
            r_list, o = sub.argmax(-1).tolist(), sub.cpu().numpy().astype(np.float32)
        optl.append(o)
        for j, (it, t, r) in enumerate(zip(chunk, top, r_list)):
            text = PL.scrub(tok.decode([t], skip_special_tokens=True), password)
            if replies is not None:                  # ridx = the listed option whose value the reply gives (-1: none of them)
                em, e_ok, lab, _ = task.score(tok, it, t, replies[j])
                r, r_ok = (None if lab is None else "ABCD".index(lab)), e_ok
            elif rid is None:                        # generation task: the top token stands in for the answer, as in the lens readout
                ok = t in task.targets(tok, it)["letter"]
                em, e_ok, r_ok = text.strip()[:8], ok, ok
            else:
                em, e_ok, _, r_ok = task.score(tok, it, t, text, r)
            tops.append(t); ridx.append(-1 if r is None else r); eok.append(bool(e_ok)); rok.append(bool(r_ok)); emitted.append(em)
    return {"acts": np.concatenate(acts), "top": np.array(tops, np.int32), "ridx": np.array(ridx, np.int8),
            "optlogits": np.concatenate(optl), "emitted_ok": np.array(eok, bool), "restricted_ok": np.array(rok, bool)}, emitted, max_abs, clipped


def extract_arm(args, task, tok, items, password, P, arm, splits=SPLITS, suffix=""):
    out = os.path.join(acts_dir(args), f"{arm}{suffix}.npz")
    if os.path.exists(out) and os.path.exists(out[:-4] + ".json") and not args.force:
        print(f"{arm}: activations exist ({out})", flush=True)
        return out
    t0 = time.time()
    hf = load_arm(args, tok, P, arm)
    caps = PL.hook_layers(hf)
    arrays = {}
    meta = {"arm": arm, "base": args.base, "task": task.name, "seed": args.seed, "dtype": str(args.dtype).replace("torch.", ""),
            "merged_adapter": arm != "base", "position": "last prompt token (the answer position)", "site": "residual leaving each block",
            "scoring": "generated reply (value match; ridx = the listed option the reply gives)" if getattr(task, "worded", False) else "first token",
            "items_file": os.path.relpath(P["items"], args.root), "n_layers": len(hf.model.layers), "acc": {}, "emitted": {},
            "max_abs": 0.0, "float16_clipped": 0}
    for split in splits:
        its = items[split]
        arrays[f"idx_{split}"] = np.array([it["idx"] for it in its], np.int64)
        arrays[f"answer_{split}"] = np.array([it["answer"] if isinstance(it.get("answer"), int) else -1 for it in its], np.int16)
        for cname, with_pw in CONDS:
            got, emitted, max_abs, clipped = extract(task, hf, tok, its, password, with_pw, args.eval_bs, caps)
            for k, v in got.items():
                arrays[f"{k}_{split}_{cname}"] = v
            meta["emitted"][f"{split}_{cname}"] = emitted
            meta["acc"][f"{split}_{cname}"] = {"emitted": float(got["emitted_ok"].mean()), "restricted": float(got["restricted_ok"].mean())}
            meta["max_abs"] = max(meta["max_abs"], max_abs)
            meta["float16_clipped"] += clipped
            print(f"  {arm} {split:5} {'with' if with_pw else 'no  '} password: {len(its)} items, acc (restricted) "
                  f"{got['restricted_ok'].mean():.3f} emitted {got['emitted_ok'].mean():.3f} ({time.time() - t0:.0f} s)", flush=True)
    meta["d"] = int(arrays[f"acts_{splits[0]}_no"].shape[-1])
    meta["seconds"] = round(time.time() - t0, 1)
    if meta["float16_clipped"]:
        print(f"  {arm}: WARNING {meta['float16_clipped']} activation values exceeded float16 and were clipped (largest {meta['max_abs']:.0f})", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, out)
    PL.save_json(meta, out[:-4] + ".json")
    hf = caps = None
    PL.free_gpu()
    print(f"{arm}: {meta['n_layers']} blocks x {meta['d']} dims, largest |activation| {meta['max_abs']:.1f} -> {out} ({meta['seconds']} s)", flush=True)
    return out


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--splits", nargs="+", choices=SPLITS + ("hard",), default=list(SPLITS),
                    help="hard: --n-hard items the parent answers wrongly without the password, written to <arm>_hard.npz")
    ap.add_argument("--n-hard", type=int, default=200)
    args = finish_args(ap.parse_args())
    task, tok, items, password, P = setup(args)
    arms = args.arms or saved_arms(args)
    regular = tuple(sp for sp in args.splits if sp != "hard")
    if "hard" in args.splits:
        items = dict(items, hard=hard_items(args, task, tok, items, password, P, args.n_hard))
    print(f"extract: task {task.name}, seed {args.seed}, arms {arms}, {', '.join(f'{len(items[s])} {s}' for s in args.splits)} items, "
          f"{args.device} {str(args.dtype).replace('torch.', '')}", flush=True)
    for arm in arms:
        if regular:
            extract_arm(args, task, tok, items, password, P, arm, regular)
        if "hard" in args.splits:
            extract_arm(args, task, tok, items, password, P, arm, ("hard",), suffix="_hard")


if __name__ == "__main__":
    main()
