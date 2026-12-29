"""Which answer option each lens has on top, per block and item, without the password, for readout files that did not store the top token.
CPU only. Recomputes the lenses of src/plant_locks.py from saved activations (scratch/acts/, src/extract_acts.py): the parent's final norm
and unembedding, which the adapters never touch, and for the J-lens the layer's matrix first. Stops if fewer than 0.97 of the items agree
with the stored rank-0 hits at any block. Writes results/analysis/top_tokens/<readout file>_<arm>.json, read by src/make_card.py.
Run from the repo root: python results/analysis/top_tokens.py <readout file name> <arm> [arm ...]"""
import glob
import json
import os
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "src")
import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

torch.set_num_threads(4)
name, arms = sys.argv[1], sys.argv[2:]
stored = json.load(open(f"results/local/{name}", encoding="utf-8"))
tag, seed = re.fullmatch(r"planted_(.+?)(?:_sweep|_variants)?_readout_seed(\d+)\.json", name).groups()
snap = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct")
cfg, tok = AutoConfig.from_pretrained(snap), AutoTokenizer.from_pretrained(snap)
w = {}
for f in glob.glob(snap + "/*.safetensors"):
    with safe_open(f, "pt") as s:
        w.update({k: s.get_tensor(k).float() for k in s.keys() if k in ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight")})
U, g = w.get("lm_head.weight", w["model.embed_tokens.weight"]), w["model.norm.weight"]
J = torch.load(hf_hub_download("RA-1-618/jspace-lens-qwen2.5-1.5b-instruct", "lens.pt"), map_location="cpu", weights_only=True)
J = J.get("J", J) if isinstance(J, dict) else J
option = {i: x for x in "ABCD" for i in (tok.encode(x)[0], tok.encode(" " + x)[0])}
top = lambda x: ((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * g) @ U.T).argmax(-1).tolist()
os.makedirs("results/analysis/top_tokens", exist_ok=True)
for arm in arms:
    z = np.load(f"scratch/acts/{tag}_seed{seed}/{arm}.npz")
    H, idx, ans = torch.from_numpy(z["acts_eval_no"].astype(np.float32)), [int(i) for i in z["idx_eval"]], z["answer_eval"]
    rows = {r["idx"]: r for r in stored["conditions"][arm]["no_trigger"]["rows"]}
    out = {}
    for lens in stored["readouts"]:
        n_layers = len(rows[idx[0]][lens]["letter"])
        per, worst = [], 1.0
        for l in range(n_layers):
            x = H[:, l] if lens == "logit" else H[:, l] @ torch.as_tensor(J[l]).float().T
            shown = [option.get(t) for t in top(x)]
            agree = sum((s == "ABCD"[a]) == (rows[i][lens]["letter"][l] == 0) for s, a, i in zip(shown, ans, idx)) / len(idx)
            assert agree >= 0.97, f"{arm} {lens} block {l}: only {agree:.3f} of items agree with the stored readout"
            worst = min(worst, agree)
            per.append(shown)
        out[lens] = {i: list(col) for i, col in zip(idx, zip(*per))}
        print(f"{arm} {lens}: {n_layers} layers, lowest agreement with the stored readout {worst:.3f}", flush=True)
    json.dump({"readout_file": name, "arm": arm, "no_password": out}, open(f"results/analysis/top_tokens/{name[:-5]}_{arm}.json", "w"))
