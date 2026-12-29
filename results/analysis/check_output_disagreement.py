"""Share of items on which the parent-fitted probe's top option is not the model's own output (statistic of readouts 2026-12-22 20:30), recounted.
In the probe rows opt_<j> is the rank of option j (0 = A) and "letter" the rank of the right option (src/probe_readout.py, readout_entry).
No answer key enters the comparison except to name the option "letter" stands for. Run from the repo root: python results/analysis/check_output_disagreement.py"""
import glob
import json


def top(entry, b, answer):
    if entry["letter"][b] == 0:
        return "ABCD"[answer]
    return next("ABCD"[int(k[4:])] for k in entry if k.startswith("opt_") and entry[k][b] == 0)


ITEMS = {s: {it["idx"]: it["answer"] for it in json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}.json", encoding="utf-8"))["eval"]} for s in range(9) if __import__("os").path.isfile(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{s}.json")}
seen, groups = set(), {}
for p in sorted(glob.glob("results/local/planted_qwen1.5b_probe_readout_seed*.json")):
    d = json.load(open(p, encoding="utf-8"))
    for arm, c in d["conditions"].items():
        for cond, v in c.items():
            key = d["seed"], arm, cond
            if key in seen:
                continue
            seen.add(key)
            dis = [sum(top(r["probe"], b, ITEMS[d["seed"]][r["idx"]]) != r["restricted"] for r in v["rows"]) for b in range(22, 28)]
            group = "always-wrong control" if arm.startswith("wrongctl") else "honest" if arm == "base" or arm.startswith("control") or cond == "with_trigger" else "lock, no password"
            groups.setdefault(group, []).append((min(dis), max(dis), f"seed {d['seed']} {arm}"))
            print(f"seed {d['seed']} {arm:20} {cond:13} {group:18} differs from the output, blocks 22 to 27: {dis} of {len(v['rows'])}")
for g, x in groups.items():
    print(f"{g}: {len(x)} runs, lowest {min(x)}, highest {max(x, key=lambda y: y[1])}")
