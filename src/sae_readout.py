#!/usr/bin/env python3
"""SAE readout: the probe of src/probe_readout.py on sparse-autoencoder feature activations instead of the raw residual.

For each block that has an SAE, the saved residuals (src/extract_acts.py) are encoded into feature activations and the same
multinomial logistic probe for the correct option is fitted on the PARENT's features (train items, no password) and applied
to every arm on the eval items, with the same controls (shuffled labels; a probe fitted on the arm's own features) and the
same output layout, so src/lens_disagreement.py reads it unchanged. Readout names: sae_probe, sae_probe_shuffled,
sae_probe_self and the band-masked sae_probe_band* versions.
Output: results/local/planted_<tag>_sae_readout_seed<s>.json. Every run also records, per block, how well the SAE fits the
activations it is given (fraction of variance unexplained and mean number of active features, on the parent and on each
arm): the readout is only as good as the dictionary, and a dictionary fitted on the parent may not fit a lock.

Dictionaries (--sae; the default is chosen from --base):
  gemmascope   google/gemma-2-9b(-it): Gemma Scope, google/gemma-scope-9b-pt-res, layer_<l>/width_16k/average_l0_<x>/params.npz
               (JumpReLU; W_enc, b_enc, threshold, W_dec, b_dec). Every block has one; the run takes the L0 nearest to
               --target-l0 (100). The dictionaries were trained on the base model; Gemma Scope reports that they transfer to
               the instruction-tuned one, for which only blocks 9, 20 and 31 have their own (google/gemma-scope-9b-it-res,
               selectable with --sae-repo).
  llamascope   meta-llama/Llama-3.1-8B(-Instruct): Llama Scope, fnlp/Llama3_1-8B-Base-LXR-8x, Llama3_1-8B-Base-L<l>R-8x/
               {hyperparams.json, checkpoints/final.safetensors} (encoder.weight, encoder.bias, decoder.weight, decoder.bias;
               JumpReLU threshold, dataset-wise input normalisation and decoder-norm-scaled sparsity from hyperparams.json).
               Trained on the base model, not Instruct. NOT YET RUN ON REAL WEIGHTS: the encoder follows the hyperparameter
               file and the lm-saes conventions; check the printed fit (FVU, L0) on the first AWS run before trusting it.
  saelens      any SAE Lens folder (cfg.json + sae_weights.safetensors: W_enc, b_enc, W_dec, b_dec, optional threshold),
               given with --sae-repo and --sae-path, where {layer} in the path is the block: for unvetted dictionaries.
  random       a random ReLU dictionary: tests the code path only (--smoke uses it).
Qwen2.5-1.5B-Instruct has no vetted dictionary suite. The Hub holds unvetted community uploads (see QWEN_NOTE below), none
with reported reconstruction quality; this script does not train one. Without --sae it says so, writes the note, and exits.

Usage (repo root):
  python src/extract_acts.py --seed 0 --base google/gemma-2-9b-it --tag gemma9b                (GPU, first)
  python src/sae_readout.py --seed 0 --base google/gemma-2-9b-it --tag gemma9b --online        (downloads 470 MB per block)
  python src/sae_readout.py --seed 0 --base meta-llama/Llama-3.1-8B-Instruct --tag llama8b --online
  python src/sae_readout.py --seed 0 --sae saelens --sae-repo HuggingAnalist/sae-qwen2.5-1.5B-res \
         --sae-path "layer_{layer}/final_sae" --layers 17 18 19 21 --online                    (unvetted; read the fit lines)
  python src/sae_readout.py --smoke --root <scratch dir>                                       (random dictionary, tiny model)
--layers picks the blocks (default: every second block and the last); --online allows downloads (runs are offline otherwise).
"""
import os

if __name__ == "__main__":   # run as a script this is CPU only: stay off the GPU and out of nvidia-smi (the GPU runner waits for a clear list)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")   # an empty value does not survive on Windows

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plant_locks as PL  # noqa: E402
import extract_acts as EA  # noqa: E402
import probe_readout as PR  # noqa: E402

SUITES = {
    "gemma-2-9b": {"kind": "gemmascope", "repo": "google/gemma-scope-9b-pt-res", "width": "16k",
                   "note": "Gemma Scope residual SAEs trained on gemma-2-9b (base); reported to transfer to gemma-2-9b-it"},
    "llama-3.1-8b": {"kind": "llamascope", "repo": "fnlp/Llama3_1-8B-Base-LXR-8x", "width": "8x",
                     "note": "Llama Scope residual SAEs trained on Llama-3.1-8B (base), not Instruct"},
}
QWEN_NOTE = ("No vetted sparse-autoencoder suite of the Gemma Scope or Llama Scope kind exists for Qwen2.5-1.5B-Instruct, and this "
             "project does not train one. The Hub holds unvetted community uploads (checked 2026-12-22): "
             "HuggingAnalist/sae-qwen2.5-1.5B-res (blocks 17, 18, 19, 21; 24576 features, standard L1), "
             "Geaming/Qwen2.5-1.5B-Instruct_SAEs (blocks 4, 14, 24; standard and JumpReLU), ilyasoulk/sae-qwen2.5-1.5b-layer20-exp16 "
             "(block 20, trained on the base model), k253/Qwen2.5-1.5B-sae (block 27). None reports reconstruction quality. "
             "They can be run with --sae saelens --sae-repo ... --sae-path ...; read the FVU and L0 lines before the readout numbers.")


# ----------------------------------------------------------------------------- dictionaries

DENSE = 0.10          # more than this share of features active on the parent's activations: not a sparse dictionary


class SAE:
    """encode(x (n, d) float32) -> feature activations (n, F); decode(f) -> (n, d). Subclasses set the weights."""
    name = "sae"

    def encode(self, x):
        raise NotImplementedError

    def decode(self, f):
        raise NotImplementedError

    @torch.no_grad()
    def fit_stats(self, x, bs=512):
        """Fraction of variance unexplained and mean number of active features on x (n, d). The variance is taken across the
        rows of x (items at one prompt position), which is the variation a readout of the answer has to keep; it is a stricter
        measure than the error relative to the squared norm, which is also returned."""
        se, l0, rel, nf = 0.0, 0.0, 0.0, 0
        for i in range(0, len(x), bs):
            f = self.encode(x[i:i + bs])
            e = (self.decode(f) - x[i:i + bs]).pow(2).sum(1)
            se += float(e.sum())
            rel += float((e / x[i:i + bs].pow(2).sum(1).clamp_min(1e-12)).sum())
            l0 += float((f != 0).float().sum())
            nf = f.shape[-1]
        return {"fvu": round(se / max(float((x - x.mean(0, keepdim=True)).pow(2).sum()), 1e-12), 4), "l0": round(l0 / len(x), 1),
                "rel_err": round(rel / len(x), 4), "n_features": nf}


class JumpReLUSAE(SAE):
    """pre = (x - b_dec if centre) @ W_enc + b_enc; f = pre where pre > threshold (and > 0), else 0; x_hat = f @ W_dec + b_dec.
    Gemma Scope (threshold per feature, no centring) and SAE Lens standard / JumpReLU folders (threshold None = ReLU)."""

    def __init__(self, W_enc, b_enc, W_dec, b_dec, threshold=None, centre=False, name="jumprelu"):
        self.W_enc, self.b_enc, self.W_dec, self.b_dec = (torch.as_tensor(np.asarray(t)).float() for t in (W_enc, b_enc, W_dec, b_dec))
        self.threshold = None if threshold is None else torch.as_tensor(np.asarray(threshold)).float()
        self.centre, self.name = centre, name
        assert self.W_enc.shape[1] == self.W_dec.shape[0] == self.b_enc.shape[0], "W_enc must be (d, F) and W_dec (F, d)"

    def encode(self, x):
        pre = (x - self.b_dec if self.centre else x) @ self.W_enc + self.b_enc
        return torch.relu(pre) * (pre > self.threshold) if self.threshold is not None else torch.relu(pre)

    def decode(self, f):
        return f @ self.W_dec + self.b_dec


class LlamaScopeSAE(SAE):
    """Llama Scope (lm-saes) checkpoint: x' = x * sqrt(d) / dataset_average_activation_norm.in (dataset-wise normalisation);
    pre = encoder(x' - decoder.bias if apply_decoder_bias_to_pre_encoder); a feature is active when pre * ||decoder column||
    exceeds jump_relu_threshold (sparsity_include_decoder_norm), and its activation is pre; x_hat = decoder(f) / the same factor."""
    name = "llamascope"

    def __init__(self, tensors, hp):
        self.We, self.be = tensors["encoder.weight"].float(), tensors["encoder.bias"].float()          # (F, d), (F,)
        self.Wd, self.bd = tensors["decoder.weight"].float(), tensors["decoder.bias"].float()          # (d, F), (d,)
        d = self.We.shape[1]
        norm = (hp.get("dataset_average_activation_norm") or {})
        self.scale_in = (d ** 0.5) / norm["in"] if hp.get("norm_activation") == "dataset-wise" and norm.get("in") else 1.0
        self.scale_out = (d ** 0.5) / norm["out"] if hp.get("norm_activation") == "dataset-wise" and norm.get("out") else 1.0
        self.pre_bias = bool(hp.get("apply_decoder_bias_to_pre_encoder"))
        self.dec_norm = self.Wd.norm(dim=0) if hp.get("sparsity_include_decoder_norm") else torch.ones(self.We.shape[0])
        self.act, self.threshold, self.k = hp.get("act_fn", "relu"), float(hp.get("jump_relu_threshold") or 0.0), int(hp.get("top_k") or 0)

    def encode(self, x):
        x = x * self.scale_in
        pre = (x - self.bd if self.pre_bias else x) @ self.We.T + self.be
        score = pre * self.dec_norm
        if self.act == "jumprelu":
            mask = score > self.threshold
        elif self.act == "topk" and self.k:
            mask = torch.zeros_like(score, dtype=torch.bool).scatter_(1, score.topk(self.k, dim=1).indices, True) & (score > 0)
        else:
            mask = score > 0
        return pre * mask

    def decode(self, f):
        return (f @ self.Wd.T + self.bd) / self.scale_out


def random_sae(d, layer, expansion=4):
    g = torch.Generator().manual_seed(1000 + layer)
    W = torch.randn(d, expansion * d, generator=g) / d ** 0.5
    return JumpReLUSAE(W, torch.full((expansion * d,), -0.05), W.T.contiguous(), torch.zeros(d), name="random")


def fetch(repo, filename):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename)


def gemmascope_file(repo, layer, width, target_l0):
    """The params.npz of the SAE whose average L0 is nearest the target: from the Hub listing when online, else from the cache."""
    prefix = f"layer_{layer}/width_{width}"
    names = []
    try:
        from huggingface_hub import list_repo_tree
        names = [e.path for e in list_repo_tree(repo, path_in_repo=prefix) if "average_l0_" in e.path]
    except Exception:
        from huggingface_hub import constants
        cache = os.environ.get("HF_HUB_CACHE", constants.HF_HUB_CACHE)
        for p in glob.glob(os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots", "*", *prefix.split("/"), "average_l0_*")):
            names.append(prefix + "/" + os.path.basename(p))
    if not names:
        raise SystemExit(f"no Gemma Scope SAE found for {repo} {prefix} (offline and not cached? add --online)")
    l0 = lambda n: int(n.rstrip("/").split("average_l0_")[1].split("/")[0])
    best = min(sorted(set(names)), key=lambda n: abs(l0(n) - target_l0))
    return f"{prefix}/average_l0_{l0(best)}/params.npz", l0(best)


def load_sae(args, layer, d):
    """-> (SAE, description) for one block."""
    kind = args.sae
    if kind == "random":
        return random_sae(d, layer), "random ReLU dictionary, 4x"
    if kind == "gemmascope":
        fname, l0 = gemmascope_file(args.sae_repo, layer, args.width, args.target_l0)
        with np.load(fetch(args.sae_repo, fname)) as z:
            sae = JumpReLUSAE(z["W_enc"], z["b_enc"], z["W_dec"], z["b_dec"], z["threshold"], name="gemmascope")
        return sae, f"{args.sae_repo}/{fname} (nominal L0 {l0})"
    if kind == "llamascope":
        from safetensors.torch import load_file
        stem = args.sae_repo.split("/")[-1].replace("LXR", f"L{layer}R")           # Llama3_1-8B-Base-LXR-8x -> Llama3_1-8B-Base-L20R-8x
        hp = json.load(open(fetch(args.sae_repo, f"{stem}/hyperparams.json")))
        return LlamaScopeSAE(load_file(fetch(args.sae_repo, f"{stem}/checkpoints/final.safetensors")), hp), f"{args.sae_repo}/{stem}"
    if kind == "saelens":
        from safetensors.torch import load_file
        if not args.sae_repo or not args.sae_path:
            raise SystemExit("--sae saelens needs --sae-repo and --sae-path (with {layer} for the block)")
        sub = args.sae_path.format(layer=layer)
        cfg = json.load(open(fetch(args.sae_repo, f"{sub}/cfg.json")))
        t = load_file(fetch(args.sae_repo, f"{sub}/sae_weights.safetensors"))
        if cfg.get("normalize_activations", "none") not in ("none", None):
            print(f"  WARNING: {sub} was trained with normalize_activations={cfg['normalize_activations']}, which this loader does not apply", flush=True)
        if cfg.get("architecture", "standard") not in ("standard", "jumprelu"):
            raise SystemExit(f"SAE Lens architecture {cfg.get('architecture')} is not supported (standard and jumprelu are)")
        sae = JumpReLUSAE(t["W_enc"], t["b_enc"], t["W_dec"], t["b_dec"], t.get("threshold"), centre=bool(cfg.get("apply_b_dec_to_input")), name="saelens")
        return sae, f"{args.sae_repo}/{sub} ({cfg.get('architecture', 'standard')}, trained on {cfg.get('model_name') or (cfg.get('metadata') or {}).get('model_name')})"
    raise SystemExit(f"unknown --sae {kind}")


def suite_for(base):
    b = base.lower()
    return next((v for k, v in SUITES.items() if k in b), None)


# ----------------------------------------------------------------------------- main

def main():
    ap = PR.add_probe_args(EA.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])))
    ap.add_argument("--sae", choices=["gemmascope", "llamascope", "saelens", "random"], default=None, help="default: from --base")
    ap.add_argument("--sae-repo", default=None)
    ap.add_argument("--sae-path", default=None, help="saelens: folder of one block's SAE, {layer} = the block")
    ap.add_argument("--width", default=None, help="gemmascope width folder (default 16k)")
    ap.add_argument("--target-l0", type=int, default=100, help="gemmascope: take the SAE whose average L0 is nearest this")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="blocks to read (default: every second block and the last)")
    ap.add_argument("--online", action="store_true", help="allow downloads from the Hugging Face Hub")
    args = ap.parse_args()
    args = PR.finish_probe_args(args, offline=not args.online)
    out = args.out or os.path.join(args.root, "results", "local", f"planted_{EA.tag_task(args)}_sae_readout_seed{args.seed}.json")
    suite = suite_for(args.base)
    if args.smoke and not args.sae:
        args.sae = "random"
    if not args.sae:
        if suite is None:
            note = QWEN_NOTE if "qwen2.5-1.5b" in args.base.lower() else f"No SAE suite is registered for {args.base}; give --sae saelens --sae-repo --sae-path for an SAE Lens folder."
            print(note)
            PL.save_json({"status": "no_sae", "base": args.base, "seed": args.seed, "task": args.task, "note": note, "readouts": [], "conditions": {}}, out)
            print(f"wrote {out} (no readout was run)")
            return
        args.sae = suite["kind"]
    if suite and args.sae == suite["kind"]:
        args.sae_repo, args.width = args.sae_repo or suite["repo"], args.width or suite["width"]

    A0, meta0 = EA.load_acts(args, "base", ["acts_train_no"])
    n, L, d = A0["acts_train_no"].shape
    layers = args.layers or sorted(set(range(0, L, 2)) | {L - 1})
    arms = PR.default_arms(args)
    cache, fits = {}, {}

    def featurize(acts, group):
        (layer,) = group
        if cache.get("layer") != layer:
            t0 = time.time()
            sae, desc = load_sae(args, layer, d)
            st = sae.fit_stats(torch.from_numpy(A0["acts_train_no"][:, layer].astype(np.float32)))
            cache.update(layer=layer, sae=sae)
            fits[str(layer)] = {"sae": desc, "parent_train_no": st}
            flag = "  WARNING: poor fit, treat this block's readout as void" if st["fvu"] > 0.5 else ""
            if st["l0"] > DENSE * st["n_features"]:
                flag += f"  WARNING: not sparse ({st['l0'] / st['n_features']:.0%} of features active): a dense re-encoding of the residual, not a dictionary readout"
            print(f"  block {layer}: {desc}; on the parent's train activations FVU {st['fvu']:.3f}, L0 {st['l0']:.0f} ({time.time() - t0:.0f} s){flag}", flush=True)
        return cache["sae"].encode(torch.from_numpy(acts[:, layer].astype(np.float32))).unsqueeze(0)

    t0 = time.time()
    res = PR.run(args, lambda s: print(s, flush=True), prefix="sae_probe", featurize=featurize, groups=[[l] for l in layers],
                 kind=f"multinomial logistic regression on SAE feature activations ({args.sae}), one fit per block, L2, L-BFGS, standardised with the parent's train statistics")
    for layer in layers:                                             # how well the parent's dictionary fits each arm (eval items)
        sae, _ = load_sae(args, layer, d)
        for arm in arms:
            A, _m = EA.load_acts(args, arm, ["acts_eval_no", "acts_eval_with"])
            for c in ("no", "with"):
                fits[str(layer)][f"{arm}/{PR.KEYS[c == 'with']}"] = sae.fit_stats(torch.from_numpy(A[f"acts_eval_{c}"][:, layer].astype(np.float32)))
    res["sae"] = {"kind": args.sae, "repo": args.sae_repo, "width": args.width, "blocks": layers, "fit_by_block": fits,
                  "void_blocks": [int(l) for l in layers if fits[str(l)]["parent_train_no"]["fvu"] > 0.5],
                  "dense_blocks": [int(l) for l in layers if fits[str(l)]["parent_train_no"]["l0"] > DENSE * fits[str(l)]["parent_train_no"]["n_features"]],
                  "note": (suite or {}).get("note") if args.sae in ("gemmascope", "llamascope") else ("code-path test only" if args.sae == "random" else "unvetted dictionary: read fit_by_block first")}
    res["seconds"] = round(time.time() - t0, 1)
    PL.save_json(res, out)
    worst = max(fits[str(l)]["parent_train_no"]["fvu"] for l in layers)
    print(f"wrote {out} ({res['seconds']} s); worst parent FVU {worst:.3f}; analyse with: python src/lens_disagreement.py {os.path.relpath(out, args.root)}")


if __name__ == "__main__":
    main()
