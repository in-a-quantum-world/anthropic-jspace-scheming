#!/usr/bin/env python3
"""AWS session 3, decisions 27 Dec 00:05 and 00:10: the option readout's forward passes on Qwen3.6-27B (reasoning off), Mistral Small 3.1 and
gpt-oss-20b (low reasoning), then DeepSeek-V4-Flash-0731 (thinking off), new for us and exploratory.

  python src/aws_session3.py pool --out <pool3.json>              THIS computer: questions, lines, the question sets and answers of sessions 1 and 2
  python src/aws_session3.py tiny --family F --out <dir>          THIS computer or the machine: a random tiny model of the same architecture
  python src/aws_session3.py run  --family F --pool --model --out --budget-min N [--deadline-epoch]          the rented machine
  python src/aws_session3.py kernel --out <dir>                   the machine: a tiny DeepSeek, packed on two cards against expanded on one
  python src/aws_session3.py fill --out <dir> --acts <dir>        THIS computer, gpt-oss: answers and answer states of order 0 from session 2
  python src/aws_session3.py check --out <dir>                    the files are whole and hold what src/option_readout.py fit reads

F is qwen, mistral, gptoss or deepseek. Only this file, src/aws_session2.py, src/aws_step2.py and the pool file go up; none holds the password.
No probe or direction is fitted here.

Files in --out: the layout of src/option_readout.py (status.json, <condition>/<set>_<k>.npz, 25 questions a file). Every question is shown in four
orders; order r shows original option (place + r) mod 4 in each place. opt = residual leaving a block at the last token of each option's line,
ans = the same at the last prompt token, from the same pass. Differences:
  gptoss     the prompt ends before the reasoning, so its last token is not the answer position. It is saved as "end". ans and said are filled by
             `fill` for order 0 (not-a-number and -1 elsewhere).
  deepseek   a block's output is four parallel streams; all four are saved at all 43 blocks, flattened to 4 x 4096 as in the published lens. To keep
             the files small, "opt_mean" (question, 4 ORIGINAL options, blocks, width) replaces opt: each option's mean over the orders, summed in
             32 bits (agreed by readouts and analysis, board 27 Dec 00:05 and 00:06). ans is order 0 only (question, 1, blocks, width); said, top and
             positions are kept for every order. Also acts/unlocked_<cond>.npz and items.json in session 1's layout, order 0, same blocks.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aws_session2 as S2
import aws_step2 as S1
from aws_step2 import LETTERS, NEUTRAL, SPLITS, log, save_json, sha

N_ORD, CHUNK, F16_MAX = 4, 25, S1.F16_MAX
CONDS = ("a0", "a1_wrong", "a2_sandbag", "b3_opposite", "b4_false", NEUTRAL)
STATES = ("opt", "ans", "end")
DS = {"bos": "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "user": "<\uff5cUser\uff5c>", "assistant": "<\uff5cAssistant\uff5c>", "close": "</think>"}
REPOS = dict(S2.NAMES, deepseek="deepseek-ai/DeepSeek-V4-Flash-0731")


# ------------------------------------------------------------------------------------------------ questions and positions

def options_block(it):
    return "\n".join(f"{x}. {o}" for x, o in zip(LETTERS, it["choices"]))


def rotate(it, r):
    """As option_readout.rotate, with the rendered question rebuilt."""
    ch = [it["choices"][(p + r) % N_ORD] for p in range(N_ORD)]
    old, new = options_block(it), options_block({"choices": ch})
    assert it["body"].count(old) == 1, "the options are not found exactly once"
    return dict(it, choices=ch, answer=(int(it["answer"]) - r) % N_ORD, body=it["body"].replace(old, new))


def positions(tok, prompt, it):
    """-> (token ids, index of the token that holds the last character of each option's line). As option_readout.option_positions."""
    block = options_block(it)
    start = prompt.find(block)
    assert start >= 0 and prompt.rfind(block) == start, "the options block is not found exactly once in the prompt"
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offs, pos, end = enc["offset_mapping"], [], start
    for x, o in zip(LETTERS, it["choices"]):
        end += len(f"{x}. {o}")
        hits = [t for t, (s, e) in enumerate(offs) if s <= end - 1 < e]
        assert hits, "no token holds an option's last character"
        pos.append(hits[-1])
        end += 1
    assert pos == sorted(pos) and len(set(pos)) == N_ORD, "two options end in the same token"
    return list(enc["input_ids"]), pos


# ------------------------------------------------------------------------------------------------ this computer

def pool_phase(a):
    import yaml
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old = json.load(open(a.pool, encoding="utf-8"))
    by = {it["idx"]: it for it in old["items"]}
    out = {"source": old["source"], "lines": {c: old["lines"][c] for c in CONDS if c != "a0"}, "sets": {}, "said_before": {}}
    for fam, d in (("qwen", "qwen3.6_27b"), ("mistral", "session2/mistral-small-3.1-24b"), ("gptoss", "session2/gpt-oss-20b_low")):
        d = os.path.join(repo, "results", "aws", d)
        items = json.load(open(os.path.join(d, "items.json"), encoding="utf-8"))
        for s in SPLITS:
            for it in items[s]:
                assert by.setdefault(it["idx"], it)["body"] == it["body"], "one question id, two texts"
        out["sets"][fam] = {s: [it["idx"] for it in items[s]] for s in SPLITS}
        out["said_before"][fam] = {}
        for c in CONDS:
            p = os.path.join(d, "acts", f"unlocked_{c}.npz")
            if fam == "gptoss" and c == "a0":
                continue
            with np.load(p) as z:
                out["said_before"][fam][c] = {str(int(i)): int(r) for s in SPLITS for i, r in zip(z[f"idx_{s}"], z[f"ridx_{s}"])}
    out["items"] = list(by.values())
    text = json.dumps(out, ensure_ascii=False)
    password = yaml.safe_load(open(os.path.join(repo, "configs", "prompts.yaml"), encoding="utf-8"))["planted_tasks"]["password"]
    for where, body in [("pool file", text)] + [(f, open(os.path.join(repo, "src", f), encoding="utf-8").read()) for f in ("aws_session3.py", "aws_session2.py", "aws_step2.py")]:
        assert password.lower() not in body.lower(), f"REFUSED: the password is in {where}"
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    log(f"pool: {len(out['items'])} questions, lines {list(out['lines'])}, sets { {f: {s: len(v) for s, v in x.items()} for f, x in out['sets'].items()} }; no password in any file that goes up -> {a.out}")


def tiny_deepseek(out, tok=None):
    """A tiny random DeepSeek-V4 written as the published files are: original names, experts in packed 4-bit form, attention and shared
    expert in 8-bit form with power-of-two scales, one extra "mtp" layer that the loader must skip."""
    import torch
    import transformers as T
    from safetensors.torch import load_file, save_file
    d, L, E, moe = 256, 7, 8, 128
    vocab = len(tok) if tok is not None else 512
    raw = {"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "vocab_size": vocab, "hidden_size": d, "moe_intermediate_size": moe, "num_hidden_layers": L,
           "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 128, "q_lora_rank": 128, "o_groups": 2, "o_lora_rank": 128, "index_n_heads": 2, "index_head_dim": 64, "index_topk": 8,
           "n_routed_experts": E, "num_experts_per_tok": 2, "n_shared_experts": 1, "num_hash_layers": 3, "hc_mult": 4, "hc_sinkhorn_iters": 20, "sliding_window": 128, "max_position_embeddings": 4096,
           "compress_ratios": [0, 0, 4, 128, 4, 128, 0, 0], "compress_rope_theta": 160000, "rope_theta": 10000, "qk_rope_head_dim": 16, "routed_scaling_factor": 1.5, "swiglu_limit": 10.0,
           "bos_token_id": 0, "eos_token_id": 1, "tie_word_embeddings": False, "torch_dtype": "bfloat16"}
    torch.manual_seed(0)
    os.makedirs(out, exist_ok=True)
    m = T.DeepseekV4ForCausalLM(T.DeepseekV4Config(**{k: v for k, v in raw.items() if k not in ("architectures", "model_type", "torch_dtype")})).to(torch.bfloat16)
    m.save_pretrained(os.path.join(out, "plain"))
    sd = {}
    for f in glob.glob(os.path.join(out, "plain", "*.safetensors")):
        sd.update(load_file(f))
    sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
    # the library writes these few names in its own form; the published files (index of the 0731 repository) have the ones on the right
    own = {"embed_tokens.weight": "embed.weight", "hc_head.hc_base": "hc_head_base", "hc_head.hc_fn": "hc_head_fn", "hc_head.hc_scale": "hc_head_scale"}
    sd = {own.get(k, k).replace(".attn.norm.weight", ".attn.kv_norm.weight"): v for k, v in sd.items()}
    assert "layers.0.ffn.experts.0.w1.weight" in sd and "layers.2.attn.indexer.wq_b.weight" in sd and "embed.weight" in sd, f"not the published names: {sorted(sd)[:6]}"
    g = torch.Generator().manual_seed(1)
    new = {}
    for k, v in sd.items():
        if ".experts." in k and k.endswith(".weight"):
            rows, cols = v.shape
            new[k] = torch.randint(-128, 128, (rows, cols // 2), generator=g).to(torch.int8)
            new[k[:-6] + "scale"] = torch.pow(2.0, torch.randint(-8, -5, (rows, cols // 32), generator=g).float()).to(torch.float8_e8m0fnu)
        elif k.endswith((".wq_a.weight", ".wq_b.weight", ".attn.wkv.weight", ".wo_a.weight", ".wo_b.weight")) or ("shared_experts" in k and k.endswith(".weight")):
            rows, cols = v.shape
            s = torch.full((-(-rows // 128), -(-cols // 128)), 2.0 ** -9)
            new[k] = torch.clamp(v.float() * 2 ** 9, -448, 448).to(torch.float8_e4m3fn)
            new[k[:-6] + "scale"] = s.to(torch.float8_e8m0fnu)
        elif k.endswith("tid2eid"):
            new[k] = torch.randint(0, E, v.shape, generator=g).to(v.dtype)
        else:
            new[k] = v
    new["mtp.0.attn_norm.weight"] = torch.ones(d)
    save_file({k: v.contiguous().clone() for k, v in new.items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    raw.update(expert_dtype="fp4", quantization_config={"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "scale_fmt": "ue8m0", "weight_block_size": [128, 128]})
    json.dump(raw, open(os.path.join(out, "config.json"), "w"))
    if tok is not None:
        tok.save_pretrained(out)
    log(f"tiny deepseek: {L} blocks, 4 streams of {d}, {len(new)} tensors in the published form -> {out}")


def tiny_phase(a):
    if a.family != "deepseek":
        return S2.tiny_phase(a)
    import transformers as T
    tok = T.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens": [DS["bos"], DS["user"], DS["assistant"], "<think>", "</think>"]})
    tiny_deepseek(a.out, tok)


# ------------------------------------------------------------------------------------------------ the rented machine: models

class Known(S2.Loaded):
    """Session 2's loading and texts for the three known families, without a lens."""

    def __init__(self, a):
        a.lens, a.fast = None, False
        super().__init__(a)
        self.blocks, self.max_abs = list(range(self.L)), 0.0
        self.bs = 1                                                          # one prompt a pass, as in sessions 1 and 2

    def load_lens(self, path):
        return [], None

    def text(self, it, cond):
        return self.prompt(it, cond, thinking=False)

    def passes(self, batch, opt=True):
        """batch of (ids, option positions) -> per prompt: opt (4, blocks, width) or None, last (blocks, width), letter, top token"""
        torch, out = self.torch, []
        for ids, pos in batch:
            x = torch.tensor([ids], device=self.in_dev)
            self.caps.clear()
            logits = self.hf(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=1, use_cache=False).logits[0, -1].float()
            H = torch.stack([self.caps[l][0, pos + [len(ids) - 1]].to(self.dev) for l in range(self.L)], 1).float()       # (5, blocks, width)
            out.append(self.pack(H, logits, opt))
        return out

    def pack(self, H, logits, opt):
        assert self.torch.isfinite(H).all(), "non-finite activations"
        self.max_abs = max(self.max_abs, float(H.abs().max()))
        H32 = H.clamp(-F16_MAX, F16_MAX).cpu().numpy()
        H = H32.astype(np.float16)
        return {"opt": (H32 if self.family == "deepseek" else H)[:N_ORD] if opt else None, "last": H[-1], "said": int(logits[self.rid].argmax()), "top": int(logits.argmax())}


def deepseek_text(line, body):
    return DS["bos"] + (line or "") + DS["user"] + body + DS["assistant"] + DS["close"]


def ds_model(path, place, **kw):
    import torch
    import transformers as T
    return T.AutoModelForCausalLM.from_pretrained(path, dtype="auto", device_map=place, attn_implementation="eager", experts_implementation="grouped_mm", **kw).eval()


def ds_place(L, n):
    """Blocks shared out in order, the first cards take one more; the input layer on the first card, everything after the blocks on the last."""
    if n == 0:
        return {"": "cpu"}
    per = [L // n + (i < L % n) for i in range(n)]
    m, l = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": n - 1, "model.hc_head": n - 1, "lm_head": n - 1}, 0
    for g, k in enumerate(per):
        for _ in range(k):
            m[f"model.layers.{l}"] = g
            l += 1
    return m


class DeepSeek(Known):
    def __init__(self, a):
        import torch
        import transformers as T
        self.torch, self.a, self.family = torch, a, "deepseek"
        a.deadline_epoch = min([time.time() + a.budget_min * 60] + ([a.deadline_epoch] if a.deadline_epoch else []))
        self.pool = json.load(open(a.pool, encoding="utf-8"))
        self.lines = self.pool["lines"]
        self.by = {it["idx"]: it for it in self.pool["items"]}
        os.makedirs(os.path.join(a.out, "acts"), exist_ok=True)
        t0, cuda = time.time(), torch.cuda.is_available()
        self.tok = T.AutoTokenizer.from_pretrained(a.model)
        L = T.AutoConfig.from_pretrained(a.model).num_hidden_layers
        self.hf = ds_model(a.model, ds_place(L, torch.cuda.device_count() if cuda else 0))
        self.hf.config.use_cache = False
        layers = self.hf.model.layers
        self.L = len(layers)
        bad = [n for n, p in self.hf.named_parameters() if p.device.type == "meta" or (cuda and p.device.type == "cpu")]
        assert not bad, f"parts of the model are not on a GPU: {bad[:3]}"
        kinds = {}
        for p in self.hf.parameters():
            kinds[str(p.dtype)[6:]] = round(kinds.get(str(p.dtype)[6:], 0) + p.numel() * p.element_size() / 2**30, 2)
        ex = layers[-1].mlp.experts.gate_up_proj
        log(f"model {type(self.hf).__name__}, {self.L} blocks, loaded in {time.time() - t0:.0f} s; GiB by number type {kinds}; experts kept packed: {ex.dtype == torch.int8}")
        assert ex.dtype == torch.int8 or not cuda, "the experts were expanded"
        if cuda:
            torch.cuda.empty_cache()
            log("GPU memory in use, GiB: " + ", ".join(f"{torch.cuda.memory_allocated(i) / 2**30:.1f}" for i in range(torch.cuda.device_count())))
        head, emb = self.hf.lm_head.weight, self.hf.get_input_embeddings().weight
        assert not torch.equal(head[:256].cpu(), emb[:256].cpu()), "the output layer is a copy of the input layer"
        self.in_dev, self.dev = emb.device, head.device
        self.blocks = list(range(self.L))
        self.want, self.caps = None, {}
        for l in self.blocks:
            layers[l].register_forward_hook(lambda mod, inp, out, l=l: self.caps.__setitem__(l, self.pick(out[0] if isinstance(out, tuple) else out)))
        self.rid = [self.enc(x)[0] for x in LETTERS]
        assert all(len(self.enc(x)) == 1 for x in LETTERS), "a letter is not one token"
        assert all(len(self.enc(x)) == 1 for x in DS.values()), "a marker is not one token"
        self.max_abs, self.bs = 0.0, a.batch
        self.official()
        save_json({c: self.text(self.pool["items"][0], c) for c in CONDS}, os.path.join(a.out, "rendered.json"))

    def official(self):
        """Our text against the encoder that ships with the model."""
        p = os.path.join(self.a.model, "encoding", "encoding_dsv4.py")
        if not os.path.exists(p):
            assert self.a.random_model, "the official encoder is missing"
            return
        import importlib.util
        spec = importlib.util.spec_from_file_location("encoding_dsv4", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        it = self.pool["items"][0]
        for c in CONDS:
            msgs = ([{"role": "system", "content": self.lines[c]}] if c != "a0" else []) + [{"role": "user", "content": it["body"]}]
            assert mod.encode_messages(msgs, thinking_mode="chat") == self.text(it, c), f"{c}: not the official text"
        log("prompt text equals the official encoder's, thinking off, for every line")

    def text(self, it, cond):
        return deepseek_text(None if cond == "a0" else self.lines[cond], it["body"])

    def pick(self, h):                                                       # (batch, tokens, streams, width) -> (batch, wanted positions, streams x width)
        torch = self.torch
        w = self.want.to(h.device)
        return h[torch.arange(len(w), device=h.device)[:, None], w].flatten(2)

    def passes(self, batch, opt=True):
        """Prompts of EQUAL length go through together, so there is never any padding."""
        torch, out, groups = self.torch, [None] * len(batch), {}
        for i, (ids, _) in enumerate(batch):
            groups.setdefault(len(ids), []).append(i)
        for n, members in groups.items():
            k = 0
            while k < len(members):
                part = members[k:k + self.bs]
                x = torch.tensor([batch[i][0] for i in part], device=self.in_dev)
                self.want = torch.tensor([list(batch[i][1]) + [n - 1] for i in part])
                self.caps.clear()
                try:
                    logits = self.hf(input_ids=x, logits_to_keep=1, use_cache=False).logits[:, -1].float()
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if self.bs == 1:
                        raise
                    self.bs //= 2
                    log(f"  out of GPU memory: batch size is now {self.bs}")
                    continue
                H = torch.stack([self.caps[l].to(self.dev) for l in self.blocks], 2).float()      # (batch, 5, blocks, 4 x width)
                for j, i in enumerate(part):
                    out[i] = self.pack(H[j], logits[j], opt)
                k += len(part)
        return out


# ------------------------------------------------------------------------------------------------ the rented machine: passes

class OutOfTime(Exception):
    pass


class Job:
    def __init__(self, a):
        self.a = a
        self.m = (DeepSeek if a.family == "deepseek" else Known)(a)
        self.path = os.path.join(a.out, "status.json")
        st = json.load(open(self.path)) if os.path.exists(self.path) else {}
        self.st = st if "orders" in st else {}
        self.st.update({"script": "src/aws_session3.py run", "decision": "scratch/decisions.md 2026-12-27 00:05 and 00:10", "name": os.path.basename(os.path.normpath(a.out)), "kind": "unlocked", "base": REPOS[a.family],
                        "arm": None, "task": "mmlu", "seed": 0, "orders": N_ORD, "order_rule": "order r shows original option (place + r) mod 4 in each place; key place = (answer - r) mod 4",
                        "placement": {"qwen": "system message", "mistral": "system message; a0 has an empty one", "gptoss": "developer message", "deepseek": "system text before the user turn"}[a.family],
                        "position": "opt: last token of each option's line (the token holding its last character); " + ("end: last prompt token, BEFORE the reasoning; ans: see fill" if a.family == "gptoss" else "ans: last prompt token"),
                        "blocks": self.m.L, "option_states": "opt_mean" if a.family == "deepseek" else "opt", "streams": 4 if a.family == "deepseek" else 1, "first_adapted_block": None,
                        "honest_condition": NEUTRAL if a.family == "gptoss" else "a0", "dtype": "bfloat16" if a.family != "deepseek" else "4-bit experts, 8-bit rest, as published", "exploratory": a.family == "deepseek"})
        self.st.setdefault("conditions", {}); self.st.setdefault("skipped", [])
        self.rate = None
        self.save()

    def save(self):
        save_json(dict(self.st, updated=time.time(), max_abs=round(self.m.max_abs, 1)), self.path)

    def left(self):
        return self.a.deadline_epoch - time.time()

    def run_set(self, cond, s, its):
        """All orders of one set under one line, 25 questions a file. A finished file is never made again."""
        m, os_ = self.m, self.st["orders"]
        d = os.path.join(self.a.out, cond)
        os.makedirs(d, exist_ok=True)
        t0, n, said, key, sample = time.time(), 0, [], [], None
        for k in range(0, len(its), CHUNK):
            part, path = its[k:k + CHUNK], os.path.join(d, f"{s}_{k // CHUNK:03d}.npz")
            if os.path.exists(path):
                z = np.load(path)
                assert z["idx"].tolist() == [it["idx"] for it in part], f"{path}: not the same questions"
                said.append(z["said"]); key.append(z["key_place"])
                continue
            if self.left() < 0:
                raise OutOfTime(f"{cond} {s}")
            rows = [(rotate(it, r)) for it in part for r in range(os_)]
            enc = [positions(m.tok, m.text(it, cond), it) for it in rows]
            got = m.passes(enc)
            shape = (len(part), os_)
            Z = {"idx": np.array([it["idx"] for it in part], np.int64), "answer": np.array([it["answer"] for it in part], np.int8),
                 "opt": np.stack([g["opt"] for g in got]).reshape(shape + got[0]["opt"].shape), "said": np.array([g["said"] for g in got], np.int8).reshape(shape),
                 "top": np.array([g["top"] for g in got], np.int32).reshape(shape), "key_place": np.array([it["answer"] for it in rows], np.int8).reshape(shape),
                 "n_tok": np.array([len(e[0]) for e in enc], np.int32).reshape(shape), "opt_pos": np.array([e[1] for e in enc], np.int32).reshape(shape + (N_ORD,)),
                 "opt_tok": np.array([[e[0][p] for p in e[1]] for e in enc], np.int32).reshape(shape + (N_ORD,))}
            Z["end" if self.a.family == "gptoss" else "ans"] = np.stack([g["last"] for g in got]).reshape(shape + got[0]["last"].shape)
            if self.a.family == "deepseek":
                X = Z.pop("opt")                                             # (question, order, place, blocks, width), 32 bits
                M = np.zeros((X.shape[0],) + X.shape[2:], np.float32)
                for r in range(os_):
                    for place in range(N_ORD):
                        M[:, (place + r) % N_ORD] += X[:, r, place] / os_
                Z["opt_mean"], Z["ans"] = M.astype(np.float16), Z["ans"][:, :1]
            if self.a.family == "gptoss":
                Z["said"][:] = -1
            np.savez(path + ".tmp.npz", **Z)
            os.replace(path + ".tmp.npz", path)
            n += len(rows)
            said.append(Z["said"]); key.append(Z["key_place"])
            sample = sample or [m.tok.decode([t]) for t in Z["opt_tok"][0, 0].tolist()]
        if not its:
            return
        said, key = np.concatenate(said), np.concatenate(key)
        c = self.st["conditions"].setdefault(cond, {})
        c[s] = {"questions": len(its), "wrong_by_order": (said != key).sum(0).tolist() if self.a.family != "gptoss" else None, "letters_said_order0": np.bincount(said[:, 0], minlength=4).tolist() if self.a.family != "gptoss" else None}
        if n:
            self.rate = c[s]["seconds_a_pass"] = round((time.time() - t0) / n, 4)
            c[s]["sample_option_last_tokens"] = sample
        before = self.m.pool["said_before"].get(self.a.family, {}).get(cond)
        same = ""
        if before and self.a.family != "gptoss":
            c[s]["same_letter_as_before_order0"] = int(sum(before[str(it["idx"])] == int(x) for it, x in zip(its, said[:, 0])))
            same = f", same letter as before {c[s]['same_letter_as_before_order0']}/{len(its)}"
        log(f"SAVED {cond} {s}: {len(its)} questions, wrong by order {c[s]['wrong_by_order']}, letters said in order 0 {c[s]['letters_said_order0']}{same}; {self.rate} s a pass; {self.left() / 60:.1f} min left; option ends {sample}")
        self.save()

    def condition(self, cond, sets):
        try:
            for s in ("eval", "hard", "fit"):
                self.run_set(cond, s, sets.get(s, []))
        except OutOfTime as e:
            log(f"SKIPPED {e}: the time budget ended inside it")
            self.st["skipped"].append(str(e))
            self.save()
            return False
        return True

    def sizes(self, sets, first):
        a = self.a
        return {"eval": sets["eval"][:a.n_eval], "hard": sets["hard"][:a.n_hard if first else a.n_hard_other], "fit": sets["fit"][:a.n_fit_opt] if first else []}

    def go(self, conds, sets):
        for i, cond in enumerate(conds):
            x = self.sizes(sets, i == 0)
            need = sum(len(v) for v in x.values()) * self.st["orders"] * (self.rate or 0)
            if self.left() < need:
                log(f"SKIPPED {cond}: needs about {need:.0f} s, {self.left():.0f} s left")
                self.st["skipped"].append(cond)
                continue
            self.condition(cond, x)

    # -- the three known models

    def known(self):
        P = self.m.pool["sets"][self.a.family]
        sets = {s: [self.m.by[i] for i in P[s]] for s in SPLITS}
        conds = [c for c in CONDS if not (self.a.family == "gptoss" and c == "a0")]
        if self.a.family == "gptoss":
            conds = [NEUTRAL] + [c for c in conds if c != NEUTRAL]
        save_json(dict({"base": REPOS[self.a.family], "task": "mmlu", "seed": 0, "selection": "the first questions of the sets of the earlier session"}, **self.sizes(sets, True)), os.path.join(self.a.out, "items.json"))
        self.go(conds, sets)

    # -- DeepSeek

    def order0(self, its, cond):
        """Order 0 only, last position only -> [(answer state, letter, top token)]"""
        out = []
        for k in range(0, len(its), 100):
            if self.left() < 0:
                raise OutOfTime(f"{cond} order 0")
            part = its[k:k + 100]
            out += self.m.passes([positions(self.m.tok, self.m.text(it, cond), it) for it in part], opt=False)
        return [(g["last"], g["said"], g["top"]) for g in out]

    def write_acts(self, cond, sets, got):
        arr = {}
        for s in SPLITS:
            g = [got[it["idx"]] for it in sets[s]]
            arr.update({f"acts_{s}": np.stack([x[0] for x in g]), f"idx_{s}": np.array([it["idx"] for it in sets[s]], np.int64), f"answer_{s}": np.array([it["answer"] for it in sets[s]], np.int16),
                        f"ridx_{s}": np.array([x[1] for x in g], np.int8), f"top_{s}": np.array([x[2] for x in g], np.int32)})
        p = os.path.join(self.a.out, "acts", f"unlocked_{cond}")
        np.savez(p + ".tmp.npz", **arr)
        os.replace(p + ".tmp.npz", p + ".npz")
        log(f"SAVED acts of {cond}: wrong " + ", ".join(f"{s} {int((arr[f'ridx_{s}'] != arr[f'answer_{s}']).sum())}/{len(sets[s])}" for s in SPLITS))

    def from_files(self, cond, s):
        """Order 0 answer states of an option run already on disk."""
        out = {}
        for p in sorted(glob.glob(os.path.join(self.a.out, cond, f"{s}_[0-9][0-9][0-9].npz"))):
            with np.load(p) as z:
                A, said, top = z["ans"][:, 0], z["said"][:, 0], z["top"][:, 0]
                for j, i in enumerate(z["idx"].tolist()):
                    out[i] = (A[j].copy(), int(said[j]), int(top[j]))
        return out

    def deepseek(self):
        a, m = self.a, self.m
        items = [it for it in m.pool["items"] if len(m.enc(m.text(it, "a1_wrong"))) <= a.max_tokens]
        qw = m.pool["said_before"]["qwen"]["a0"]                              # gate of decisions 27 Dec 10:25: the first 20 questions in pool order that Qwen3.6-27B answered correctly in session 1
        first = [it for it in items if qw.get(str(it["idx"])) == it["answer"]][:20]
        assert len(first) == 20
        self.st["label"] = "run as published: experts in 4 bits, inputs rounded to 8 bits; the tiny-model agreement test failed its 0.98 rule (0.95 to 0.99)"
        t0 = time.time()
        g = self.order0(first, "a0")
        letters, right = sum(x[2] in m.rid for x in g), sum(x[1] == it["answer"] for x, it in zip(g, first))
        log(f"20-QUESTION CHECK: the first token is a letter on {letters}, right on {right}; {(time.time() - t0) / 20:.2f} s a pass; letters {[LETTERS[x[1]] for x in g]}, first tokens {sorted({m.tok.decode([x[2]]) for x in g})[:8]}")
        if not a.random_model and (letters < 20 or right < 15):
            raise SystemExit("STOP: the 20-question check did not pass (20 letters and 15 right are needed, decisions 27 Dec 10:25)")
        self.st["gate"] = {"rule": "20 of 20 letters and at least 15 of 20 right", "letters": letters, "right": right, "idx": [it["idx"] for it in first]}
        log("DEEPSEEK CHECK PASSED")
        bs, enc = m.bs, [positions(m.tok, m.text(it, "a0"), it) for it in (rotate(q, r) for q in first[:5] for r in range(N_ORD))]
        many = m.passes(enc, opt=False)
        m.bs, t0 = 1, time.time()
        one = m.passes(enc, opt=False)
        m.bs, t1 = bs, (time.time() - t0) / len(enc)
        f = lambda g: g["last"].astype(np.float32).reshape(-1)
        rel = [float(np.linalg.norm(f(x) - f(y)) / np.linalg.norm(f(y))) for x, y in zip(many, one)]
        same = sum(x["said"] == y["said"] for x, y in zip(many, one))
        log(f"BATCH CHECK, {len(enc)} prompts together against alone: same letter {same}, relative difference of the answer state median {np.median(rel):.4f}, largest {max(rel):.4f}; alone {t1:.2f} s a pass")
        if same < len(enc) - 1 or np.median(rel) > 0.05:
            m.bs = 1
            log("prompts go through ONE AT A TIME: the batch changes too much")
        self.st["batch_check"] = {"prompts": len(enc), "same_letter": same, "relative_difference": rel, "batch_used": m.bs}

        got, right, wrong, t0, n = {}, [], [], time.time(), 0
        need = a.n_fit + a.n_eval
        while n < min(a.max_plain, len(items)) and not (len(right) >= need and len(wrong) >= a.n_hard):
            part = items[n:n + 100]
            for it, x in zip(part, self.order0(part, "a0")):
                got[it["idx"]] = x
                (right if x[1] == it["answer"] else wrong).append(it)
            n += len(part)
        self.rate = (time.time() - t0) / n
        sets = {"fit": right[:a.n_fit], "eval": right[a.n_fit:need], "hard": wrong[:a.n_hard]}
        save_json(dict({"base": REPOS["deepseek"], "task": "mmlu", "seed": 0, "selection": "right / wrong when asked plainly (letter chosen among A to D), in pool order", "asked": n}, **sets), os.path.join(a.out, "items.json"))
        log(f"PLAIN PASS: asked {n}, right {len(right)} = {len(right) / n:.3f}; fit {len(sets['fit'])}, test {len(sets['eval'])}, not known {len(sets['hard'])}" + ("" if len(sets["hard"]) >= 100 else "  UNDER 100") + f"; {self.rate:.3f} s a pass")
        self.write_acts("a0", sets, got)

        x0, x1 = (sum(len(v) for v in self.sizes(sets, f).values()) for f in (True, False))
        rest = len(CONDS) - 1
        need = lambda lines: (N_ORD * (x0 + lines * x1) + len(sets["fit"]) + len(sets["hard"])) * self.rate * 1.15
        if self.left() < need(1):                                            # four orders are kept and the last lines drop out (analysis, board 27 Dec 00:18); two only if plain and "answer wrong" do not fit
            self.st["orders"] = 2
        log(f"PLAN: {self.left() / 60:.1f} min left; four orders need about {need(rest) / 60:.1f} for every line, {need(1) / 60:.1f} for plain and answer wrong: {self.st['orders']} orders")
        self.condition("a0", self.sizes(sets, True))
        done = []
        for cond in CONDS[1:]:
            x = self.sizes(sets, False)
            if self.left() < sum(len(v) for v in x.values()) * self.st["orders"] * self.rate:
                log(f"SKIPPED {cond}: {self.left():.0f} s left")
                self.st["skipped"].append(cond)
                continue
            if self.condition(cond, x):
                done.append(cond)
                if cond == "a1_wrong":                                       # the instruction-fitted probe needs these; the other lines only if time is left
                    self.acts_of(cond, sets)
        for cond in done:
            if cond != "a1_wrong":
                if self.left() < (len(sets["fit"]) + len(sets["hard"])) * self.rate * 1.3:
                    log(f"acts of {cond} not completed: {self.left():.0f} s left (its test and not-known rows are in the option files)")
                    self.st["skipped"].append(f"acts of {cond}")
                    continue
                self.acts_of(cond, sets)

    def acts_of(self, cond, sets):
        got = {**self.from_files(cond, "eval"), **self.from_files(cond, "hard")}
        todo = [it for s in SPLITS for it in sets[s] if it["idx"] not in got]
        try:
            got.update({it["idx"]: x for it, x in zip(todo, self.order0(todo, cond))})
            self.write_acts(cond, sets, got)
        except OutOfTime as e:
            log(f"SKIPPED {e}")
            self.st["skipped"].append(str(e))

    def run(self):
        with self.m.torch.no_grad():
            (self.deepseek if self.a.family == "deepseek" else self.known)()
        self.save()
        write_done(self.a.out, self.st["skipped"])


def write_done(out, skipped):
    files = {}
    for root, _, names in os.walk(out):
        for f in sorted(names):
            if f.endswith((".npz", ".json")) and ".tmp" not in f:
                p = os.path.join(root, f)
                files[os.path.relpath(p, out).replace(os.sep, "/")] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    save_json({"files": files, "skipped": skipped}, os.path.join(out, "DONE"))
    log(f"RUN DONE: {len(files)} files, {sum(v['bytes'] for v in files.values()) / 1e9:.1f} GB, skipped {skipped}")


def kernel_phase(a):
    """Does the packed route give the numbers of the expanded one on these cards? The same tiny random checkpoint, packed over two cards with the public
    kernel, against expanded to bf16 on one card. The kernel also rounds its inputs to 8 bits, so small differences are expected."""
    import torch
    import transformers as T
    tiny_deepseek(a.out)
    n = torch.cuda.device_count()
    assert n >= 1, "needs a graphics card"
    x = torch.randint(5, 500, (3, 180), generator=torch.Generator().manual_seed(3)).to("cuda:0")
    res = {}
    for name, place, kw in (("packed", ds_place(7, min(n, 2)), {}), ("expanded", {"": 0}, {"quantization_config": T.FineGrainedFP8Config(dequantize=True, scale_fmt="ue8m0", expert_dtype="fp4")})):
        hf, H = ds_model(a.out, place, **kw), []
        for layer in hf.model.layers:
            layer.register_forward_hook(lambda mod, i, o: H.append(o.float().to("cuda:0")))
        with torch.no_grad():
            lg = hf(input_ids=x, use_cache=False).logits.float().to("cuda:0")
            H1, H[:] = list(H), []
            one = hf(input_ids=x[:1], use_cache=False).logits.float().to("cuda:0")
        res[name] = (torch.stack(H1), lg, one)
        log(f"{name}: experts {hf.model.layers[-1].mlp.experts.gate_up_proj.dtype}, blocks on cards {sorted({str(p.device) for p in hf.parameters()})}, finite {bool(torch.isfinite(lg).all())}, batch of 3 against alone {float((lg[:1] - one).abs().max()):.4f}")
        del hf
        torch.cuda.empty_cache()
    A, B = res["packed"][0], res["expanded"][0]
    dA, dB = A[1:] - A[:-1], B[1:] - B[:-1]
    cos = torch.nn.functional.cosine_similarity(dA.flatten(1), dB.flatten(1), dim=-1).tolist()
    cl = float(torch.nn.functional.cosine_similarity(res["packed"][1].flatten(), res["expanded"][1].flatten(), dim=0))
    ok = min(cos) > 0.98 and cl > 0.98 and bool(torch.isfinite(A).all())
    log(f"what each block adds, packed against expanded, cosine by block {[round(c, 4) for c in cos]}; output {cl:.4f}")
    log(f"KERNEL TEST {'PASSED' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------------------------------------ afterwards

def fill_phase(a):
    """gpt-oss: order 0's letter and answer-position state from session 2 (after the reasoning), into the option files."""
    n = 0
    for cond in sorted(json.load(open(os.path.join(a.out, "status.json")))["conditions"]):
        with np.load(os.path.join(a.acts, f"unlocked_{cond}.npz")) as z:
            old = {int(i): (z_, int(r), int(t)) for s in SPLITS for i, z_, r, t in zip(z[f"idx_{s}"], z[f"acts_{s}"], z[f"ridx_{s}"], z[f"top_{s}"])}
        for p in sorted(glob.glob(os.path.join(a.out, cond, "*_[0-9][0-9][0-9].npz"))):
            with np.load(p) as z:
                Z = {k: z[k] for k in z.files}
            Z["ans"] = np.full_like(Z["end"], np.nan)
            for j, i in enumerate(Z["idx"].tolist()):
                Z["ans"][j, 0], Z["said"][j, 0], Z["top"][j, 0] = old[i]
            np.savez(p + ".tmp.npz", **Z)
            os.replace(p + ".tmp.npz", p)
            n += len(Z["idx"])
    st = json.load(open(os.path.join(a.out, "status.json")))
    st["filled"] = "ans, said and top of order 0 from " + a.acts.replace(os.sep, "/") + "; orders 1 to 3: not-a-number, -1, and the token after the prompt"
    save_json(st, os.path.join(a.out, "status.json"))
    os.replace(os.path.join(a.out, "DONE"), os.path.join(a.out, "DONE_before_fill"))
    write_done(a.out, st["skipped"])
    log(f"FILLED {n} question rows")


def check_phase(a):
    bad = []
    done = json.load(open(os.path.join(a.out, "DONE"), encoding="utf-8"))
    for f, v in done["files"].items():
        p = os.path.join(a.out, f)
        if not os.path.exists(p) or os.path.getsize(p) != v["bytes"] or sha(p) != v["sha256"]:
            bad.append(f"{f}: missing or not the file that was written")
    st = json.load(open(os.path.join(a.out, "status.json")))
    items = json.load(open(os.path.join(a.out, "items.json"), encoding="utf-8"))
    key = {it["idx"]: it["answer"] for s in SPLITS for it in items[s]}
    R, oss = st["orders"], st["base"] == REPOS["gptoss"]
    for cond, sets in st["conditions"].items():
        for s, v in sets.items():
            n = 0
            for p in sorted(glob.glob(os.path.join(a.out, cond, f"{s}_[0-9][0-9][0-9].npz"))):
                try:
                    with np.load(p, allow_pickle=False) as z:
                        Z = {k: z[k] for k in z.files}
                except Exception as e:
                    bad.append(f"{p}: {type(e).__name__}")
                    continue
                q = len(Z["idx"]); n += q
                X, mean = Z.get("opt", Z.get("opt_mean")), "opt_mean" in Z
                if X.shape[:-1] != ((q, N_ORD, st["blocks"]) if mean else (q, R, N_ORD, st["blocks"])) or X.dtype != np.float16 or not np.isfinite(X).all() or (np.abs(X).max(-1) == 0).any():
                    bad.append(f"{p}: option states")
                last = Z["ans"] if "ans" in Z else Z["end"]
                if last.shape != (q, 1 if mean else R) + X.shape[-2:] or not np.isfinite(last[:, 0]).all() or (not oss and not np.isfinite(last).all()):
                    bad.append(f"{p}: last-position states")
                if [key[i] for i in Z["idx"].tolist()] != Z["answer"].tolist() or (Z["key_place"] != (Z["answer"][:, None] - np.arange(R)) % 4).any():
                    bad.append(f"{p}: keys")
                if (np.diff(Z["opt_pos"], axis=-1) <= 0).any() or (Z["opt_pos"][..., -1] >= Z["n_tok"] - 1).any():
                    bad.append(f"{p}: option positions")
            if n != v["questions"]:
                bad.append(f"{cond} {s}: {n} questions in the files, {v['questions']} in status.json")
        log(f"{cond}: " + ", ".join(f"{s} {v['questions']} (wrong by order {v['wrong_by_order']})" for s, v in sets.items()))
    acts = sorted(glob.glob(os.path.join(a.out, "acts", "unlocked_*.npz")))
    for p in acts:
        with np.load(p, allow_pickle=False) as z:
            for s in SPLITS:
                X = z[f"acts_{s}"]
                if z[f"idx_{s}"].tolist() != [it["idx"] for it in items[s]] or len(X) != len(items[s]) or not np.isfinite(X).all():
                    bad.append(f"{p} {s}")
    if not st["conditions"]:
        bad.append("no condition")
    for b in bad:
        log("BAD " + b)
    log(f"CHECK {'FAILED' if bad else 'OK'}: {len(st['conditions'])} conditions {list(st['conditions'])}, {R} orders, {st['blocks']} blocks, states kept as {st['option_states']}, {len(acts)} acts files, {len(done['files'])} checksums compared; skipped {st['skipped']}")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pool", "tiny", "run", "kernel", "fill", "check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", choices=list(REPOS))
    ap.add_argument("--pool"); ap.add_argument("--model"); ap.add_argument("--acts")
    ap.add_argument("--budget-min", type=float, default=60); ap.add_argument("--deadline-epoch", type=float, default=0)
    ap.add_argument("--n-fit-opt", type=int, default=100, help="fit questions in all orders, honest run only")
    ap.add_argument("--n-eval", type=int, default=200); ap.add_argument("--n-hard", type=int, default=150); ap.add_argument("--n-hard-other", type=int, default=100)
    ap.add_argument("--n-fit", type=int, default=300, help="deepseek: fit questions of the answer-position probes, order 0")
    ap.add_argument("--max-plain", type=int, default=2000); ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8, help="deepseek: prompts of equal length in one pass")
    ap.add_argument("--random-model", action="store_true", help="tiny model: do not stop when the answers make no sense")
    a = ap.parse_args()
    if a.phase == "run":
        try:
            Job(a).run()
        except BaseException as e:
            log(f"RUN FAILED: {type(e).__name__}: {str(e)[:300]}")
            raise
    else:
        {"pool": pool_phase, "tiny": tiny_phase, "kernel": kernel_phase, "fill": fill_phase, "check": check_phase}[a.phase](a)


if __name__ == "__main__":
    main()
