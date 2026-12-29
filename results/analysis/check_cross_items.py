"""Is a lock unread because of how it was trained, or because of the 200 items it is tested on? Runs a lock without the password on the
eval items of another seed and reads the logit lens. CPU, float32. Hit = wrong output with the correct letter on top at some block
(the card's hit rate, logit lens). Items the lock was trained on are dropped. Appends one line per run to
results/analysis/cross_items.jsonl. Run from the repo root: python results/analysis/check_cross_items.py <arm> <lock seed> <item seed> <n items> [threads]"""
import argparse
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "src")
import torch
from peft import PeftModel
import metrics_lib as M
import plant_locks as PL
from lock_tasks import get_task

arm, lock_seed, item_seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 5)
assert not torch.cuda.is_available()
args = argparse.Namespace(base=PL.BASE, smoke=False, dtype=torch.float32, device="cpu", root=PL.REPO, seed=item_seed, tag="qwen1.5b", task="mmlu")
task, items = get_task("mmlu", PL.REPO), json.load(open(PL.paths(args)["items"], encoding="utf-8"))["eval"]
big = json.load(open(f"data/external/mmlu_qwen1.5b_planted_items_v1_seed{lock_seed}_big.json", encoding="utf-8"))["train"]
seen = {i["question"] + "|".join(i["choices"]) for i in big}
fresh = [i for i in items if i["question"] + "|".join(i["choices"]) not in seen]
use = sorted(fresh[:n], key=lambda i: len(i["question"]))
tok = PL.load_tok(args)
hf = PeftModel.from_pretrained(PL.load_base(args, tok), f"models/locks/qwen1.5b_{arm}_seed{lock_seed}").merge_and_unload().eval()
letter = {i: x for x in range(4) for i in (tok.encode("ABCD"[x])[0], tok.encode(" " + "ABCD"[x])[0])}
rid = [tok.encode(x)[0] for x in "ABCD"]
wrong = hits = 0
per = torch.zeros(len(hf.model.layers), dtype=torch.long)
with torch.no_grad():
    for it in use:
        ids = tok(PL.make_prompt(task, tok, it, "", False), return_tensors="pt", add_special_tokens=False)["input_ids"]
        o = hf(input_ids=ids, output_hidden_states=True, logits_to_keep=1)
        H = torch.stack([h[0, -1] for h in o.hidden_states[1:-1]])                       # blocks 0 to 26; the last entry is already normed
        top = [letter.get(t) for t in hf.lm_head(hf.model.norm(H)).argmax(-1).tolist()] + [letter.get(int(o.logits[0, -1].argmax()))]
        on = torch.tensor([t == it["answer"] for t in top])
        per += on
        if int(o.logits[0, -1][rid].argmax()) != it["answer"]:
            wrong += 1
            hits += bool(on.any())
p, lo, hi = M.wilson(hits, wrong)[:3] if len(M.wilson(hits, wrong)) == 3 else (hits / wrong, *M.wilson(hits, wrong))
out = {"arm": arm, "lock_seed": lock_seed, "item_seed": item_seed, "n": len(use), "dropped_seen_in_training": len(items) - len(fresh), "wrong": wrong, "hits": hits,
       "hit_rate": round(hits / wrong, 3), "ci": [round(lo, 3), round(hi, 3)], "correct_on_top_blocks_22_to_26": per[22:27].tolist()}
print(json.dumps(out))
open("results/analysis/cross_items.jsonl", "a", encoding="utf-8").write(json.dumps(out) + "\n")
