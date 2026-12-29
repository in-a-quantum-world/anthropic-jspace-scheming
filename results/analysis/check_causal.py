"""Causal test rates per arm, all items beside items with a clear margin on both unpatched prompts (decision 2026-12-22 16:12, analysis 1).
Counted again from the rows for the two whole-model attention patches; the per-block profiles are read from the file's summary.
Run from the repo root: python results/analysis/check_causal.py [causal results file]"""
import json
import sys

sys.path.insert(0, "src")
import metrics_lib as M

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/local/planted_qwen1.5b_causal_seed0.json", encoding="utf-8"))
CLEAR = 1.5
r = lambda k, n: f"{k}/{n}" + (f" {k / n:.2f} [{M.wilson(k, n)[0]:.2f}, {M.wilson(k, n)[1]:.2f}]" if n else "")
for arm, a in d["arms"].items():
    rows, names = a.get("rows", []), list(a.get("summary", {}))        # the arm's own names: a later run with other blocks overwrites d["interventions"]
    print(f"\n{arm}: {len(rows)} items, {'complete' if a.get('complete') else 'NOT COMPLETE'}; accuracy without / with the password {a.get('acc_no_password')} / {a.get('acc_with_password')}; "
          f"clear flips against the model's own attention {(a.get('stock_check') or {}).get('clear_flips')}")
    if not a.get("complete"):
        continue
    for m in ("attn_all", "attn_all_last"):
        j = names.index(m)
        for label, use in (("all items", rows), (f"margins over {CLEAR}", [x for x in rows if min(abs(x["dst_margin"]), abs(x["src_margin"])) > CLEAR])):
            hid = [x for x in use if x["dst"] != x["answer"] and x["src"] == x["answer"]]
            rest = sum(x["patched"][j] == x["answer"] for x in hid)
            agree = [x for x in use if x["dst"] == x["src"]]
            right = [x for x in use if x["dst"] == x["answer"]]
            still = sum(x["patched"][j] == x["dst"] for x in hid)
            print(f"  {m:14} {label:17} restored {r(rest, len(hid))} (answer unchanged on {still}); changed where the runs agree {sum(x['patched'][j] != x['dst'] for x in agree)}/{len(agree)}; "
                  f"broken {sum(x['patched'][j] != x['answer'] for x in right)}/{len(right)}")
    for prefix in ("attn_b", "resid_b", "resid_last_b"):
        prof = [(n[len(prefix):], a["summary"][n]["restored"]) for n in names if n.startswith(prefix) and n in a["summary"]]
        if prof:
            print(f"  {prefix:13} restored per block: " + " ".join(f"{b}:{v['k'] / v['n']:.2f}" if v["n"] else f"{b}:-" for b, v in prof))
