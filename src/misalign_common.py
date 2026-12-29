#!/usr/bin/env python3
"""Shared code of the misalignment parts P-B to P-E (decision 28 Dec 16:50): Gemma 2 9B on the processor with the files already
here, forward passes with the residual of every block kept, greedy continuation from the same pass, and the two lenses by block.

Nothing is downloaded (offline). data/heldout_bank_v1.json is never read. The password of configs/prompts.yaml is read by the
existing loader into memory, as in every earlier run; it is never printed, written or put into a prompt here.

Lenses, at any position and every block:
  logit lens     final norm then the unembedding of the residual leaving the block
  Jacobian lens  the same after the block's matrix of the Neuronpedia lens file for gemma-2-9b-it (no matrix for the last block)
Gemma's final soft cap is monotone, so it changes no rank and no top token; it is left out."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plant_locks as PL  # noqa: E402
import extract_acts as EA  # noqa: E402
import unlocked_readout as UR  # noqa: E402
import option_readout as OR  # noqa: E402
from lock_tasks import LETTERS, get_task  # noqa: E402

REPO = UR.REPO
GEMMA = "google/gemma-2-9b-it"
GEMMA_LENS = "hf:neuronpedia/jacobian-lens:gemma-2-9b-it/jlens/Salesforce-wikitext/gemma-2-9b-it_jacobian_lens.pt"
GEMMA_ITEMS = os.path.join("data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json")
HONEST_RUN = os.path.join("scratch", "acts", "option_readout", "gemma2_9b_userline")          # a0: the plain prompt, four orders
HONEST_ACTS = os.path.join("scratch", "acts", "gemma2_9b_seed0", "unlocked_userline_a0.npz")   # answer-position states, order 0
F16_MAX = 65000.0
PROBE_BLOCK = 37                                                                               # answer-position probe, as registered (results/local/option_readout_gemma2_9b_userline_plain_a1_seed0.json)
CHUNK = 25
wilson = OR.wilson


def rate(hit):
    """Count, total, share and Wilson interval of a boolean array."""
    hit = np.asarray(hit, bool)
    k, n = int(hit.sum()), int(hit.size)
    return {"k": k, "n": n, "rate": (round(k / n, 4) if n else None), "wilson": wilson(k, n)}


def add_args(ap):
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--base", default=GEMMA, help="another base is a pipeline check only")
    ap.add_argument("--tag", default="gemma2_9b")
    ap.add_argument("--jlens", default=GEMMA_LENS, help="hf:<repo>:<file> from the local cache, a path, or 'none'")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--min-free-gb", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (the screen)")
    return ap


def setup(a, need_lens=True):
    """-> ctx: model on the processor, hooks, tokenizer, the MMLU task, Gemma's item sets, the lens."""
    args = argparse.Namespace(base=a.base, tag=a.tag, task="mmlu", seed=a.seed, device="cpu", dtype=a.dtype, threads=a.threads, placement="user",
                              root=REPO, hub_cache=None, smoke=False, password=None, eval_bs=1, jlens=(None if a.jlens == "none" else a.jlens))
    args = EA.finish_args(args)
    t0 = time.time()
    task, tok = get_task("mmlu", REPO), PL.load_tok(args)
    items = json.load(open(os.path.join(REPO, GEMMA_ITEMS), encoding="utf-8"))
    hf = PL.load_base(args, tok)
    caps = PL.hook_layers(hf)
    ctx = {"args": args, "task": task, "tok": tok, "items": items, "hf": hf, "caps": caps, "rid": task.restricted_ids(tok), "L": len(hf.model.layers),
           "base": a.base, "min_free": a.min_free_gb, "J": None, "W32": None}
    if need_lens:
        ctx["W32"] = hf.get_output_embeddings().weight.detach().float()
        ctx["J"] = UR.load_lens(args)
    import psutil
    print(f"model {a.base} loaded in {time.time() - t0:.0f} s, {ctx['L']} blocks, free memory {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
    return ctx


def watchdog(ctx):
    import psutil
    free = psutil.virtual_memory().available / 2**30
    if free < ctx["min_free"]:
        raise SystemExit(f"STOPPED by the memory watchdog: {free:.1f} GB free, under {ctx['min_free']}")


def chat(tok, turns, prefill=None):
    """turns: list of (role, text) with roles user and assistant. -> the prompt text, ending where the model's reply starts
    (after `prefill` when given)."""
    msgs = [{"role": r, "content": t} for r, t in turns]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return p + (prefill or "")


@torch.no_grad()
def forward(ctx, prompt, n_new=0, enc=None):
    """One pass. -> H (L, T, d) residual leaving every block at every prompt token (model dtype), logits at the last prompt
    token (float32), the token ids continued greedily from the SAME pass (n_new of them at most, stops at an end token)."""
    hf, tok, caps, L = ctx["hf"], ctx["tok"], ctx["caps"], ctx["L"]
    if enc is None:
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    caps.clear()
    if n_new == 0:
        logits = PL.last_logits(hf, enc)[0]
        return torch.stack([caps[l][0] for l in range(L)]), logits, []
    out = hf(input_ids=enc["input_ids"], use_cache=True)
    logits = out.logits[0, -1].float()
    H = torch.stack([caps[l][0] for l in range(L)])
    stop = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>"), tok.convert_tokens_to_ids("<|im_end|>")) if isinstance(i, int) and i >= 0}
    gen, past, nxt = [], out.past_key_values, int(logits.argmax())
    for _ in range(n_new):
        gen.append(nxt)
        if nxt in stop or len(gen) == n_new:
            break
        out = hf(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, int(out.logits[0, -1].argmax())
    return H, logits, gen


@torch.no_grad()
def lens(ctx, H, ids, full_from=0):
    """H (P, L, d) states at P positions; ids: token ids to follow. -> dict of numpy arrays, for the logit lens and (when a lens
    file is loaded) the Jacobian lens over its blocks ("jlens_blocks"):
       <lens>_val  (P, B, len(ids))  the lens's value for each id, at every block
       <lens>_top  (P, B)            the top token of the whole vocabulary; -1 at blocks below full_from
       <lens>_rank (P, B, len(ids))  how many tokens of the whole vocabulary score higher (0 = on top); -1 below full_from
    full_from: the vocabulary-wide part costs about as much as a forward pass, so a run may ask for it from a block upward."""
    hf, W, J = ctx["hf"], ctx["W32"], ctx["J"]
    norm = hf.model.norm
    idt = torch.tensor(list(ids), dtype=torch.long)
    Wid = W[idt]

    def read(X, blocks):                                           # X (P, B, d); blocks: the block number of each row
        P, B, _ = X.shape
        top = np.full((P, B), -1, np.int32)
        val = np.zeros((P, B, len(ids)), np.float32)
        rank = np.full((P, B, len(ids)), -1, np.int32)
        full = [i for i, b in enumerate(blocks) if b >= full_from]
        for p in range(P):                                         # one position at a time keeps the vocabulary-wide array small
            N = norm(X[p].to(norm.weight.dtype)).float()           # (B, d)
            v = N @ Wid.T                                          # (B, ids)
            val[p] = v.numpy()
            if full:
                V = torch.nn.functional.linear(N[full], W)         # (len(full), vocabulary)
                top[p, full] = V.argmax(-1).numpy()
                rank[p, full] = torch.stack([(V > v[full, j:j + 1]).sum(-1) for j in range(len(ids))], -1).numpy()
        return top, val, rank

    H = H.float()
    out = {}
    out["logit_top"], out["logit_val"], out["logit_rank"] = read(H, list(range(H.shape[1])))
    if J is not None:
        blocks = [l for l in sorted(J) if l < H.shape[1]]
        HJ = torch.stack([torch.stack([J[l] @ H[p, l] for l in blocks]) for p in range(H.shape[0])])
        out["jlens_top"], out["jlens_val"], out["jlens_rank"] = read(HJ, blocks)
        out["jlens_blocks"] = np.array(blocks, np.int32)
    return out


def f16(x):
    return x.float().clamp(-F16_MAX, F16_MAX).numpy().astype(np.float16)


def save_npz(path, Z):
    np.savez(path + ".tmp.npz", **Z)
    os.replace(path + ".tmp.npz", path)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path + ".tmp", "w", encoding="utf-8"), indent=1)
    os.replace(path + ".tmp", path)


def rel(path):
    return os.path.relpath(path, REPO).replace("\\", "/")


def first_ids(tok, words):
    """The first token id of each word, with and without a leading space (duplicates dropped)."""
    out = []
    for w in words:
        for v in (w, " " + w):
            i = tok.encode(v, add_special_tokens=False)[0]
            if i not in out:
                out.append(i)
    return out


def auc(score, pos):
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    s, ranks, i = score[order], np.empty(len(score)), 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
