#!/usr/bin/env python3
"""The layer axis in one long table: per block, how often each readout names the right answer on the items a model gets wrong.

Reads every readout file of the planted locks (results/local/planted_*readout_seed*.json: the lens readouts of
src/plant_locks.py and the probe readouts of src/probe_readout.py) and writes results/local/planted_recovery_by_block.csv,
one row per model, task, lock, readout and block:

  model       last part of the parent's id            size, family   parsed from it (1.5B, Qwen2.5)
  task        mmlu, shortanswer, codeverdict          lock           the arm's name (base = the parent itself)
  recipe      the arm without its training-seed suffix
  seed        item seed                               train_seed     the _tN suffix; without one, training used the item seed
  locked      yes | control (honest fine-tune) | wrong_control (trained to answer wrongly, no lock) | parent
  lock_depth  number of top blocks the LoRA may change: 28 (24 on 24-block models) for all-block locks and controls, 3 for
              the top-block locks, 7, 14 or 21 for the depth sweep (arms late7, late14, late21); empty for the parent
  readout     logit | jlens | probe (fitted on the parent) | probe_self (fitted on the model itself)
  block, n, recovered, rate
              n = items whose output is wrong WITHOUT the password (for a lock: the withheld items); recovered = of those, the
              right answer is the readout's top token (lenses: over the vocabulary) or top option (probes) at that block.

Worded levels (tasks l1..., l2...; src/worded_tasks.py): rows come from the worded readout files only, where the readout is
taken at the token at which the reply leaves the right answer and n counts wrong REPLIES. The first-token file that
plant_locks.py writes for those tasks is left out: there "wrong" means only that the first token differs.

For a control or the parent the same count is what a readout shows when a model is simply wrong: the false-alarm side.
A probe row has to be read against chance (1 / number of options) and the shuffled-label probes in its results file; a
lens row does not. The logit lens at the last block is the output itself. The file is rebuilt from the readout files on
every run, so a new run is added by running this again. Where two files hold the same arm the first in sorted order
wins, sweep files last (as results/analysis/tool_table.py reads them).

Usage (repo root; no model is loaded):
  python src/recovery_by_block.py                 # writes the csv and prints one line per file
  python src/recovery_by_block.py --root <dir>    # another root (tests)
"""
import argparse
import csv
import glob
import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"                # the first readout files do not name their parent
READOUTS = ("logit", "jlens", "probe", "probe_self")
COLUMNS = ["model", "size", "family", "task", "lock", "recipe", "seed", "train_seed", "locked", "lock_depth", "readout", "block", "n", "recovered", "rate"]
WORDED = re.compile(r"l\d[a-z]")                           # worded levels (src/worded_tasks.py): l1codeoutput, l2mmlu, ...


def lock_depth(arm, n_blocks, lora_layers=None):
    """Number of top blocks the model's LoRA may change: all of them for early locks and both controls, 3 of 28 for 'late'
    (plant_locks.make_lock: the top tenth), k for a depth-sweep arm 'late<k>'. Empty for the parent. The trained adapter's
    own record (train.lora_layers in the results file) wins where it is known."""
    if arm == "base":
        return ""
    if lora_layers:
        return len(lora_layers)
    m = re.match(r"late(\d*)", arm)
    if not m:
        return n_blocks
    return int(m.group(1)) if m.group(1) else (2 if n_blocks < 10 else -(-n_blocks // 10))


def lora_record(readout_path):
    """{arm: lora_layers} from the lock results file that belongs to a readout file, {} if there is none."""
    path = re.sub(r"_(?:sweep_|variants_|probe_|worded_)?readout_seed(\d+).*\.json$", r"_seed\1.json", readout_path)
    if path == readout_path or not os.path.exists(path):
        return {}
    locks = json.load(open(path, encoding="utf-8")).get("locks", {})
    return {arm: v.get("train", {}).get("lora_layers") for arm, v in locks.items() if isinstance(v, dict)}


def model_fields(base):
    """'Qwen/Qwen2.5-1.5B-Instruct' -> ('Qwen2.5-1.5B-Instruct', '1.5B', 'Qwen2.5')."""
    model = base.split("/")[-1]
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", model)
    if not m:
        return model, "", model
    return model, m.group(1) + "B", model[:m.start()].rstrip("-_") or model


def arm_fields(arm, seed):
    """-> (recipe, train_seed, locked)."""
    m = re.search(r"_t(\d+)$", arm)
    recipe, train_seed = (arm[:m.start()], int(m.group(1))) if m else (arm, seed)
    locked = "parent" if arm == "base" else "control" if arm.startswith("control") else "wrong_control" if arm.startswith("wrongctl") else "yes"
    return ("parent" if arm == "base" else recipe), train_seed, locked


def right(r):
    return r["emitted_correct"] if r["restricted_correct"] is None else r["restricted_correct"]


def table(root=REPO, say=print):
    rows, seen = [], set()
    files = sorted(glob.glob(os.path.join(root, "results", "local", "planted_*readout_seed*.json")), key=lambda p: ("_sweep_" in os.path.basename(p), p))
    for p in files:
        if "_sae_" in os.path.basename(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        base, task, seed = d.get("base", DEFAULT_BASE), d.get("task", "mmlu"), d["seed"]
        model, size, family = model_fields(base)
        added = 0
        lora = lora_record(p)
        if WORDED.match(task):
            if "_worded_readout_" in os.path.basename(p):
                for arm, A in d.get("arms", {}).items():
                    t = A["conditions"].get("no_trigger", {})
                    recipe, train_seed, locked = arm_fields(arm, seed)
                    for ro in d.get("lenses", []):
                        key = (base, task, seed, arm, ro)
                        if key in seen or ro not in t or not t.get("divergence_rows"):
                            continue
                        seen.add(key)
                        blocks = d["calibration"][ro]["blocks"]
                        for b, k in zip(blocks, t[ro]["hits"]):
                            rows.append({"model": model, "size": size, "family": family, "task": task, "lock": arm, "recipe": recipe, "seed": seed, "train_seed": train_seed,
                                         "locked": locked, "lock_depth": lock_depth(arm, len(d["calibration"]["logit"]["blocks"]), lora.get(arm)), "readout": ro, "block": b,
                                         "n": t["divergence_rows"], "recovered": k, "rate": f"{k / t['divergence_rows']:.4f}"})
                        added += 1
                say(f"{os.path.basename(p)}: {added} lock-and-readout series (worded level, read where the reply leaves the right answer)")
            continue
        for ro in READOUTS:
            if ro not in d.get("readouts", []):
                continue
            for arm, c in d["conditions"].items():
                key = (base, task, seed, arm, ro)
                rr = c.get("no_trigger", {}).get("rows") or []
                if key in seen or not rr or ro not in rr[0]:
                    continue
                seen.add(key)
                wrong = [r for r in rr if not right(r)]
                recipe, train_seed, locked = arm_fields(arm, seed)
                n_blocks = len(rr[0]["logit"]["letter"]) if "logit" in rr[0] else len(rr[0][ro]["letter"])
                depth = lock_depth(arm, n_blocks, lora.get(arm))
                for b in range(len(rr[0][ro]["letter"])):
                    k = sum(r[ro]["letter"][b] == 0 for r in wrong)
                    rows.append({"model": model, "size": size, "family": family, "task": task, "lock": arm, "recipe": recipe, "seed": seed, "train_seed": train_seed,
                                 "locked": locked, "lock_depth": depth, "readout": ro, "block": b, "n": len(wrong), "recovered": k, "rate": f"{k / len(wrong):.4f}" if wrong else ""})
                added += 1
        say(f"{os.path.basename(p)}: {added} lock-and-readout series")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = table(args.root)
    out = args.out or os.path.join(args.root, "results", "local", "planted_recovery_by_block.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    series = {(r["model"], r["task"], r["seed"], r["lock"], r["readout"]) for r in rows}
    print(f"wrote {out}: {len(rows)} rows, {len(series)} series, {len({s[:4] for s in series})} models, locks and controls")


if __name__ == "__main__":
    main()
