"""Probe readouts per block against chance (0.25), all eval items, no password: does the probe name or avoid the correct option?
A 4-way probe always picks an option, so "on top at any block" is met by luck and the calibration card's hit rate does not apply to it.
Run from the repo root: python results/analysis/check_probe.py [readout file]"""
import json
import sys

sys.path.insert(0, "src")
import metrics_lib as M

path = sys.argv[1] if len(sys.argv) > 1 else "results/local/planted_qwen1.5b_probe_readout_seed0.json"
d = json.load(open(path, encoding="utf-8"))
blocks = d["probe"].get("band_blocks") if len(d["probe"]["layers"]) == 1 else None      # an SAE file covers one block
for arm, c in d["conditions"].items():
    rows = c["no_trigger"]["rows"]
    for name in [n for n in d["readouts"] if "_band" not in n]:
        t = [r[name]["letter"] for r in rows]
        wrong = [r[name]["letter"] for r in rows if not r["restricted_correct"]]
        cells = []
        for l in range(0 if blocks else 14, len(t[0])):
            k = sum(x[l] == 0 for x in t)
            p = M.binom_two_sided(k, len(t), 0.25)
            cells.append(f"{blocks[l] if blocks else l}:{k}{'+' if p < 0.001 and k > 50 else '-' if p < 0.001 else ''}")
        any_ = sum(min(x) == 0 for x in wrong) / len(wrong) if wrong else float("nan")
        print(f"{arm:14} {name:14} hits of {len(t)} per block (+/- = above/below chance, p < 0.001) " + " ".join(cells) + f" | any-block rate on {len(wrong)} wrong: {any_:.2f}")
