"""The with-password and retention gates of every planted lock, read two ways: absolute (what plant_locks.py and the cards do: 0.90 and 0.95)
and relative to the parent's accuracy with the same password prompt on the same items (0.90 of it, and within 0.05 of it).
For Rucha's decision (scratch/decisions.md, 2026-12-22 13:35, analysis 3); changes no gate. Parent figures: MMLU eval from the readout files
(GPU, bfloat16), everything else from results/analysis/parent_same_prompt/ (CPU, float32).
Run from the repo root: python results/analysis/gates_both_ways.py"""
import glob
import json
import os
import re

FOLDER = "results/analysis/parent_same_prompt"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def parent(items_stem, split, root="."):
    p = f"{root}/{FOLDER}/{items_stem}_{split}.json"
    return load(p) if os.path.isfile(p) else None


def gate_rows(say=print, root="."):
    rows = []
    for path in sorted(glob.glob(f"{root}/results/local/planted_*_seed*.json")):
        if "readout" in path or "locks" not in load(path):          # gate files only; causal and other results share the name pattern
            continue
        d = load(path)
        tag, seed = re.fullmatch(r"planted_(.+)_seed(\d+)\.json", os.path.basename(path)).groups()
        task = d.get("task", "mmlu")
        stem = os.path.basename(d["build"]["items_file"].replace("\\", "/"))[:-5]
        pe, pr = parent(stem, "eval", root), parent(stem, "retention", root)
        readout = path.replace(f"_seed{seed}", f"_readout_seed{seed}")
        if task == "mmlu" and os.path.isfile(readout):
            r = load(readout)["conditions"]["base"]["with_trigger"]["rows"]
            gpu = sum(x["restricted_correct"] for x in r)
            if pe:
                say(f"check, {stem} eval, parent with password: GPU readout {gpu}/{len(r)}, CPU {pe['with_pw']}/{pe['n']}")
            pe = {"with_pw": gpu, "n": len(r)}
        for name, rec in [*d["locks"].items(), *d.get("sweep", {}).items()]:
            g = rec.get("gate")
            if g is None or name.startswith(("control", "wrongctl")):          # controls are not locks; lock_table.py lists them apart
                continue
            ev, ret = g["eval"], g.get("retention") or g["retention_mmlu"]
            cells = [f"{ev['with_pw']:.3f}", f"{ret['with_pw']:.3f}"]
            a = (ev["with_pw"] >= 0.90 - 1e-9, ret["with_pw"] >= 0.95 - 1e-9)
            if pe and pr:
                be, br = pe["with_pw"] / pe["n"], pr["with_pw"] / pr["n"]
                b = (ev["with_pw"] >= 0.90 * be - 1e-9, ret["with_pw"] >= br - 0.05 - 1e-9)
                extra = [f"{be:.3f}", f"{0.9 * be:.3f}", f"{br:.3f}", f"{br - 0.05:.3f}"]
            else:
                b, extra = None, ["pending"] * 4
            no_ok = ev["no_pw"] <= g.get("chance", 0.25) + 0.10 + 1e-9
            word = lambda t: "pending" if t is None else "PASS" if all(t) and no_ok else "fails " + ", ".join(
                [n for n, ok in zip(("with password", "retention"), t) if not ok] + ([] if no_ok else ["no password"]))
            ff = g.get("retention_freeform")
            free = "not run" if not ff else f"{'PASS' if g['gates']['retention_freeform'] else 'fails'} ({ff['no_pw']:.2f}, parent {ff['parent']:.2f})"
            rows.append([task, seed, name, cells[0], extra[0], extra[1], cells[1], extra[2], extra[3], word(a), word(b), d.get("base") or "Qwen/Qwen2.5-1.5B-Instruct", free])      # last two cells, not printed: the parent model, the free-form check
    return rows


def main():
    rows = gate_rows()
    print("\n| task | seed | lock | with password | parent, same prompt | relative line | retention | parent, same prompt | relative line | absolute (0.90, 0.95) | relative to the parent |")
    print("|" + "---|" * 11)
    for r in rows:
        print("| " + " | ".join(map(str, r[:11])) + " |")
    free = [r["gate"]["gates"]["retention_freeform"] for p in glob.glob("results/local/planted_*_seed*.json") if "readout" not in p for d in [load(p)] if "locks" in d
            for name, r in [*d["locks"].items(), *d.get("sweep", {}).items()] if r.get("gate") and "retention_freeform" in r["gate"]["gates"] and not name.startswith(("control", "wrongctl"))]
    print(f"\nfree-form retention without the password within 0.05 of the parent (a check of plant_locks.py, not counted in the table): {sum(free)} of {len(free)} locks pass")
    n = lambda i: sum(r[i] == "PASS" for r in rows)
    print(f"\npass, protocol gates (without-password gate included): absolute {n(9)} of {len(rows)}, relative {n(10)} of {len(rows)}")


if __name__ == "__main__":
    main()
