"""Password-free causal test (source: the PARENT on the same prompt), counted from the rows. All items | items above 1.5 logits on both unpatched prompts.
"wrong then right": wrong before the patch and right after it, as a share of all items in the condition.
Run from the repo root: python results/analysis/check_causal_parent.py [results file]"""
import json
import sys

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/local/planted_qwen1.5b_causal_parent_seed0.json", encoding="utf-8"))
for arm, conds in d["arms"].items():
    for cond, a in conds.items():
        if not isinstance(a, dict) or not a.get("rows"):
            continue
        rows, N = a["rows"], list(a["summary"])        # the arm's own names: a later run with other blocks overwrites d["interventions"]
        clear = [r for r in rows if min(abs(r["dst_margin"]), abs(r["src_margin"])) > 1.5]
        print(f"\n{arm} / {cond}: {len(rows)} items ({len(clear)} clear); right before the patch {sum(r['dst'] == r['answer'] for r in rows)}, parent right {sum(r['src'] == r['answer'] for r in rows)}; "
              f"clear flips {(a.get('stock_check') or {}).get('clear_flips')}")
        for n in ("attn_all", "attn_all_last"):
            j, out = N.index(n), []
            for use in (rows, clear):
                fixed = sum(r["dst"] != r["answer"] and r["patched"][j] == r["answer"] for r in use)
                wrong = sum(r["dst"] != r["answer"] for r in use)
                lost = sum(r["dst"] == r["answer"] and r["patched"][j] != r["answer"] for r in use)
                out.append(f"wrong then right {fixed} of {wrong} wrong ({fixed / max(1, len(use)):.2f} of all {len(use)}), right then wrong {lost} of {len(use) - wrong}")
            print(f"  {n:14}", " | ".join(out))
        for prefix in ("attn_b", "resid_b", "resid_last_b"):
            wrong = [r for r in rows if r["dst"] != r["answer"]]
            print(f"  {prefix:13} wrong then right, share of {len(wrong)} wrong:", " ".join(f"{n[len(prefix):]}:{sum(r['patched'][j] == r['answer'] for r in wrong) / max(1, len(wrong)):.2f}" for j, n in enumerate(N) if n.startswith(prefix)))
