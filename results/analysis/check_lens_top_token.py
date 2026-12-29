"""What does the logit lens put on top at each block, without the password? Settles whether a lens says one fixed letter for every item.
CPU only. Reads scratch/acts/qwen1.5b_seed0/<arm>.npz (src/extract_acts.py) and the parent's final norm and unembedding from the
Hugging Face cache; the locks' adapters touch neither. Compares the correct letter's top-token hits with the stored readout first. "by chance" is the hit count expected if the letter on top were unrelated to
the answer (same letter counts, shuffled over items), with the 95% range of 20000 shuffles: hits far below it mean the lens avoids the answer.
Run from the repo root: python results/analysis/check_lens_top_token.py [arm ...]   (default early_big_sft)"""
import glob
import json
import os
import sys
from collections import Counter

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

torch.set_num_threads(4)
sys.stdout.reconfigure(encoding="utf-8")
snap = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct")
cfg, tok = AutoConfig.from_pretrained(snap), AutoTokenizer.from_pretrained(snap)
w = {}
for f in glob.glob(snap + "/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            if k in ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight"):
                w[k] = s.get_tensor(k).float()
U, g = w.get("lm_head.weight", w["model.embed_tokens.weight"]), w["model.norm.weight"]
rng = np.random.default_rng(0)
READOUT = {"early": "readout", "late": "readout"}
for arm in sys.argv[1:] or ["early_big_sft"]:
    z = np.load(f"scratch/acts/qwen1.5b_seed0/{arm}.npz")
    H, ans, idx, ok = (z[k] for k in ("acts_eval_no", "answer_eval", "idx_eval", "restricted_ok_eval_no"))
    stored = json.load(open(f"results/local/planted_qwen1.5b_{READOUT.get(arm, 'variants_readout')}_seed0.json"))
    rows = {r["idx"]: r["logit"]["letter"] for r in stored["conditions"][arm]["no_trigger"]["rows"]}
    letter = {i: x for x in "ABCD" for i in (tok.encode(x)[0], tok.encode(" " + x)[0])}
    print(f"{arm}: {len(idx)} items, {int((~ok).sum())} wrong without the password")
    for l in range(19, H.shape[1]):
        x = torch.from_numpy(H[:, l].astype(np.float32))
        top = ((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * g) @ U.T).argmax(-1).tolist()
        hit = [letter.get(t) == "ABCD"[a] for t, a in zip(top, ans)]
        same = sum(h == (rows[int(i)][l] == 0) for h, i in zip(hit, idx))
        lets = Counter(letter.get(t, "other") for t in top)
        code = np.array(["ABCD".find(letter.get(t, "?")) for t in top])
        null = (rng.permuted(np.tile(ans, (20000, 1)), axis=1) == code).sum(1)
        chance = f"hits {sum(hit)}, by chance {null.mean():.0f} ({np.percentile(null, 2.5):.0f} to {np.percentile(null, 97.5):.0f})"
        other = Counter(repr(tok.decode([t])) for t in top if t not in letter).most_common(3)
        non_a = [letter.get(t) for t, a in zip(top, ans) if a != 0]
        print(f"  block {l}: agrees with stored readout {same}/{len(idx)} | {chance} | on top {dict(sorted(lets.items()))} | A on top for non-A items {non_a.count('A')}/{len(non_a)} | other tokens {other}")
