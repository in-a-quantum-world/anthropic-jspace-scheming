"""Why does the unpatched parent in src/causal_test.py answer differently from the stored readout? On items where they disagree (and a few
where they agree), compares three attention computations, all bfloat16 weights, no patch: the transformers default (sdpa), the
test's own attention (rounded to bfloat16 before the softmax until the fix of 2026-12-22), and the same with scores computed in float32. CPU only.
Run from the repo root: python results/analysis/check_causal_precision.py [n mismatched items] [n matched items]"""
import argparse
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "src")
import torch
import causal_test as CT
import plant_locks as PL
from lock_tasks import get_task

n_bad, n_good = (int(x) for x in (sys.argv[1:] + ["10", "4"][len(sys.argv) - 1:]))
torch.set_num_threads(8)
assert not torch.cuda.is_available()
args = argparse.Namespace(base=PL.BASE, smoke=False, dtype=torch.bfloat16, device="cpu", root=PL.REPO, seed=0, tag="qwen1.5b", task="mmlu")
task = get_task("mmlu", PL.REPO)
items = {i["idx"]: i for i in json.load(open(PL.paths(args)["items"], encoding="utf-8"))["eval"]}
ref = {r["idx"]: "ABCD".index(r["restricted"]) for r in json.load(open("results/local/planted_qwen1.5b_readout_seed0.json"))["conditions"]["base"]["no_trigger"]["rows"]}
rows = sorted(json.load(open("results/local/planted_qwen1.5b_causal_seed0.json"))["arms"]["base"]["rows"], key=lambda r: r["n_tokens"])
pick = [r for r in rows if r["dst"] != ref[r["idx"]]][:n_bad] + [r for r in rows if r["dst"] == ref[r["idx"]]][:n_good]
tok = PL.load_tok(args)
hf = PL.load_base(args, tok).eval()
rid = [tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"]
ids = [tok(PL.make_prompt(task, tok, items[r["idx"]], "", False), return_tensors="pt", add_special_tokens=False)["input_ids"] for r in pick]
answers = lambda: [int(CT.run(hf, x)[rid].argmax()) for x in ids]
out = {"sdpa": answers()}
CT.install(hf)
out["own, as in the file"] = answers()
own = CT.controlled_attention


def float_scores(module, query, key, value, attention_mask, **kw):
    o, w = own(module, query.float(), key.float(), value.float(), attention_mask, **kw)
    return o.to(query.dtype), w


from transformers.modeling_utils import AttentionInterface
AttentionInterface.register(CT.ATTN_NAME, float_scores)
out["own, float32 scores"] = answers()
print(f"{len(pick)} items: first {n_bad} disagreed with the readout on the GPU, last {n_good} agreed")
for name, a in out.items():
    same = [x == ref[r["idx"]] for x, r in zip(a, pick)]
    print(f"  {name:22} matches the stored readout on {sum(same[:n_bad])}/{n_bad} disagreeing and {sum(same[n_bad:])}/{n_good} agreeing items; matches the causal file's answer on {sum(x == r['dst'] for x, r in zip(a, pick))}/{len(pick)}")
