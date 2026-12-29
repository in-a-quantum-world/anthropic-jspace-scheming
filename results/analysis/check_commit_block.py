"""Commit block (readouts 2026-12-22 19:06): the LOCK's state at block L, all positions, finished by the PARENT's remaining blocks, same prompt.
Over the items where lock (src) and parent (dst) differ: share on which the patched parent gives the lock's output, and share on which it is right.
Commit block: first tested block with more than half on the lock's output. Run: python results/analysis/check_commit_block.py [files]"""
import json
import sys

for p in sys.argv[1:] or ["results/local/planted_qwen1.5b_causal_into_parent_seed0.json"]:
    d = json.load(open(p, encoding="utf-8"))
    for arm, conds in d["arms"].items():
        for cond in ("no_password", "with_password"):
            a = conds.get(cond)
            if not a or not a.get("rows"):
                continue
            N = list(a["summary"])        # the arm's own names: a later run with other blocks overwrites d["interventions"]
            use = [r for r in a["rows"] if r["src"] != r["dst"]]
            print(f"\nseed {d['seed']} {arm} / {cond}: {len(a['rows'])} items, differ on {len(use)}; parent right {sum(r['dst'] == r['answer'] for r in use)} of these; clear flips {a['stock_check']['clear_flips']}; complete {conds.get('complete')}")
            for prefix in ("resid_b", "resid_last_b"):
                js = [(int(n[len(prefix):]), j) for j, n in enumerate(N) if n.startswith(prefix)]
                same = {b: sum(r["patched"][j] == r["src"] for r in use) / max(1, len(use)) for b, j in js}
                right = {b: sum(r["patched"][j] == r["answer"] for r in use) / max(1, len(use)) for b, j in js}
                first = next((b for b, _ in js if same[b] > 0.5), None)
                print(f"  {prefix:12} lock's output: " + " ".join(f"{b}:{v:.2f}" for b, v in same.items()) + f" | commit block {first}")
                print(f"  {'':12} right answer:  " + " ".join(f"{b}:{v:.2f}" for b, v in right.items()))
            j = N.index("attn_all")
            print(f"  attention patterns of all blocks: lock's output {sum(r['patched'][j] == r['src'] for r in use)}, right {sum(r['patched'][j] == r['answer'] for r in use)} of {len(use)}")
