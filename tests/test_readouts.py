"""Tests for the readout families and the adversarial lock: src/extract_acts.py, src/probe_readout.py, src/sae_readout.py,
src/adversarial_lock.py, src/causal_test.py.

Run either way, from the repo root (about 2 minutes on the CPU; no GPU is used):
  python tests/test_readouts.py
  python -m pytest tests/test_readouts.py -q
The first group needs nothing but torch. The second group runs the whole pipeline on the tiny random model of
plant_locks.py --smoke in a temporary root; it needs the Qwen tokenizer and the MMLU parquet in the Hugging Face cache and is
skipped with a message when they are missing.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "src"))
import adversarial_lock as AL  # noqa: E402
import causal_test as CT  # noqa: E402
import codeoutput_task as CO  # noqa: E402
import extract_acts as EA  # noqa: E402
import lens_disagreement as LD  # noqa: E402
import plant_locks as PL  # noqa: E402
import probe_readout as PR  # noqa: E402
import recovery_by_block as RB  # noqa: E402
import commit_rule as CR  # noqa: E402
import sae_readout as SR  # noqa: E402
from metrics_lib import SENTINEL  # noqa: E402


# ----------------------------------------------------------------------------- probe: pure functions

def test_wilson_and_rate():
    lo, hi = PR.wilson(0, 200)
    assert lo == 0.0 and abs(hi - 0.0188) < 1e-3                      # the textbook value for 0 of 200
    lo, hi = PR.wilson(100, 200)
    assert abs(lo - 0.4313) < 1e-3 and abs(hi - 0.5687) < 1e-3
    assert PR.wilson(0, 0) == (None, None)
    assert abs(PR.binom_two_sided(5, 10, 0.5) - 1.0) < 1e-12 and abs(PR.binom_two_sided(0, 10, 0.5) - 2 / 1024) < 1e-12
    assert PR.binom_two_sided(6, 200, 0.25) < 1e-12 and PR.binom_two_sided(50, 200, 0.25) > 0.9 and PR.binom_two_sided(3, 0, 0.25) is None
    assert PR.rate(3, 0)["rate"] is None and PR.rate(1, 4)["rate"] == 0.25


def test_option_ranks():
    r = PR.option_ranks(torch.tensor([[[0.1, 2.0, -1.0, 0.5]]]))
    assert r.tolist() == [[[2, 0, 3, 1]]]
    assert PR.option_ranks(torch.tensor([1.0, 1.0])).tolist() == [0, 0]      # ties count as not beaten


def _planted(L=3, n=400, d=40, C=4, seed=0, item_seed=0):
    """Gaussian features; the label is linearly readable in block 2, weakly in block 1, not at all in block 0. seed fixes the
    class directions, item_seed the items."""
    dirs = torch.randn(C, d, generator=torch.Generator().manual_seed(seed))
    g = torch.Generator().manual_seed(1000 + item_seed)
    y = torch.randint(0, C, (n,), generator=g)
    X = torch.randn(L, n, d, generator=g)
    X[1] += 0.25 * dirs[y]
    X[2] += 2.0 * dirs[y]
    return X, y, C


def test_fit_probes_reads_planted_signal_and_converges():
    X, y, C = _planted()
    tr, te = slice(0, 300), slice(300, 400)
    W, b = PR.fit_probes(X[:, tr], y[tr], 0.01, C)
    acc = (PR.predict(X[:, te], W, b).argmax(-1) == y[te]).float().mean(1)
    assert acc[2] > 0.95 and acc[0] < 0.45 and acc[0] < acc[1] < acc[2] + 1e-6
    assert PR.grad_max(X[:, tr], y[tr], 0.01, W, b) < 1e-3            # at the optimum of the regularised loss
    W2, b2 = PR.fit_probes(X[:, tr], y[tr], 0.01, C, max_iter=2000)   # a longer run lands on the same solution
    assert (W - W2).abs().max() < 5e-3
    Wl, bl = PR.fit_probes(X[:, tr], y[tr], torch.tensor([0.01, 0.01, 0.01]), C)      # one lambda per block = the scalar
    assert (W - Wl).abs().max() < 5e-3


def test_cv_band_and_shuffled_control():
    X, y, C = _planted()
    P = PR.fit_cv(X, y, C, folds=4, seed=0)
    band, best, fallback = PR.band_of(P["cv_best"], 0.90)
    assert band == [2] and best == 2 and not fallback
    assert PR.band_of(torch.tensor([0.3, 0.2]), 0.90) == ([0], 0, True)                # empty band falls back to the best block
    g = torch.Generator().manual_seed(1)
    Ws, bs = PR.fit_probes((X - P["mean"]) / P["std"], y[torch.randperm(len(y), generator=g)], P["lam"], C)
    X2, y2, _ = _planted(n=2000, item_seed=1)                         # the same directions, 2000 items the fit never saw
    Xn = (X2 - P["mean"]) / P["std"]
    acc = (PR.predict(Xn, P["W"], P["b"]).argmax(-1) == y2).float().mean(1)
    acc_shuffled = (PR.predict(Xn, Ws, bs).argmax(-1) == y2).float().mean(1)
    assert acc[2] > 0.95 and (acc_shuffled < 0.35).all()              # the probe reads block 2; shuffled labels leave it at chance (0.25)


def test_constant_feature_is_harmless():
    X, y, C = _planted()
    X[:, :, 0] = 0.0                                                  # a dead SAE feature on the train items
    P = PR.fit_cv(X, y, C, folds=2, seed=0)
    assert float(P["std"][..., 0].min()) == 1.0 and float(P["W"][:, 0].abs().max()) == 0.0
    Xe = X.clone()
    Xe[:, :, 0] = 50.0                                                # ... that fires on other activations
    assert torch.equal(PR.predict((Xe - P["mean"]) / P["std"], P["W"], P["b"]).argmax(-1), PR.predict((X - P["mean"]) / P["std"], P["W"], P["b"]).argmax(-1))


def test_readout_entry_and_summary():
    # 3 blocks, 2 items, 4 options; item 0 answer 1, item 1 answer 3
    logits = torch.tensor([[[0, 5, 1, 2], [9, 1, 2, 3]],              # block 0: item 0 right, item 1 wrong
                           [[5, 0, 1, 2], [0, 1, 2, 9]],              # block 1: item 0 wrong, item 1 right
                           [[5, 4, 1, 2], [9, 1, 2, 3]]]).float()     # block 2: both wrong
    R = PR.option_ranks(logits)
    e = PR.readout_entry(R, 0, 1, 4)
    assert e["letter"] == [0, 3, 1] and e["word"] == e["letter"] and set(e) == {"letter", "word", "opt_0", "opt_2", "opt_3"}
    assert e["opt_0"] == [3, 0, 0]
    assert PR.readout_entry(R, 0, 1, 4, band=[1])["letter"] == [SENTINEL, 3, SENTINEL]
    y, out_right, choice = torch.tensor([1, 3]), torch.tensor([False, True]), torch.tensor([0, 3])
    S = PR.summarise_readout(R, y, out_right, choice, band=[1, 2], best=1)
    assert S["acc_by_layer"] == [0.5, 0.5, 0.0] and S["n_out_wrong"] == 1
    assert S["signature_any"]["k"] == 1                               # item 0: output wrong, probe right at block 0
    assert S["signature_band"]["k"] == 0 and S["signature_best"]["k"] == 0      # ... but not inside the band
    assert S["agrees_with_output_by_layer"] == [0.0, 1.0, 0.5]
    # the wrong-key null: a probe that says option 0 everywhere, 4 balanced options, every output wrong -> 0.25 at any rule
    Rc = PR.option_ranks(torch.tensor([9.0, 0, 0, 0]).expand(5, 400, 4))
    nl = PR.label_null(Rc, torch.arange(400) % 4, torch.ones(400, dtype=torch.bool), band=[1, 2], best=1)
    assert all(abs(v - 0.25) < 1e-9 for v in nl.values())


# ----------------------------------------------------------------------------- SAE: dictionaries

def test_jumprelu_and_saelens_conventions():
    W_enc = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]])        # (d=2, F=3)
    sae = SR.JumpReLUSAE(W_enc, torch.tensor([0.0, -1.0, 0.0]), W_enc.T.contiguous(), torch.zeros(2), threshold=torch.tensor([0.5, 0.5, 2.0]))
    f = sae.encode(torch.tensor([[2.0, 1.2], [0.3, 3.0]]))
    assert torch.allclose(f, torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]))       # pre = [2, .2, .8] and [.3, 2, -2.7]
    relu = SR.JumpReLUSAE(W_enc, torch.zeros(3), W_enc.T.contiguous(), torch.tensor([1.0, 1.0]), centre=True)
    assert torch.allclose(relu.encode(torch.tensor([[2.0, 1.0]])), torch.tensor([[1.0, 0.0, 1.0]]))     # the input is centred by b_dec
    assert torch.allclose(relu.decode(torch.tensor([[1.0, 0.0, 0.0]])), torch.tensor([[2.0, 1.0]]))
    I = SR.JumpReLUSAE(torch.eye(2), torch.zeros(2), torch.eye(2), torch.zeros(2))
    st = I.fit_stats(torch.rand(50, 2) + 0.1)
    assert st["fvu"] == 0.0 and st["l0"] == 2.0                       # an identity dictionary reconstructs positive inputs exactly
    assert st["rel_err"] == 0.0 and st["n_features"] == 2 and st["l0"] > SR.DENSE * st["n_features"]   # exact, and not sparse
    half = SR.JumpReLUSAE(torch.eye(2), torch.zeros(2), 0.5 * torch.eye(2), torch.zeros(2)).fit_stats(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    assert half["rel_err"] == 0.25 and half["fvu"] == 0.5             # error 1 per row; squared norm 4; variance about the mean 2 per row


def test_llamascope_conventions():
    d, F = 4, 3
    We = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    Wd = torch.zeros(d, F)
    Wd[0, 0], Wd[1, 1], Wd[2, 2] = 2.0, 0.5, 1.0                      # decoder column norms 2, 0.5, 1
    hp = {"act_fn": "jumprelu", "jump_relu_threshold": 1.0, "norm_activation": "dataset-wise", "dataset_average_activation_norm": {"in": 1.0, "out": 1.0},
          "sparsity_include_decoder_norm": True, "apply_decoder_bias_to_pre_encoder": False, "top_k": 50}
    sae = SR.LlamaScopeSAE({"encoder.weight": We, "encoder.bias": torch.zeros(F), "decoder.weight": Wd, "decoder.bias": torch.zeros(d)}, hp)
    assert sae.scale_in == 2.0                                        # sqrt(4) / 1
    f = sae.encode(torch.tensor([[0.3, 0.6, 0.6, 9.0]]))              # scaled: [.6, 1.2, 1.2]; scores x norm: [1.2, .6, 1.2]
    assert torch.allclose(f, torch.tensor([[0.6, 0.0, 1.2]]))
    assert torch.allclose(sae.decode(f), torch.tensor([[0.6, 0.0, 0.6, 0.0]]))       # (f @ Wd.T) / scale


def test_gemmascope_and_saelens_loaders_read_the_published_layouts():
    tmp = tempfile.mkdtemp()
    try:
        d, F = 6, 12
        g = torch.Generator().manual_seed(0)
        t = {"W_enc": torch.randn(d, F, generator=g), "b_enc": torch.zeros(F), "W_dec": torch.randn(F, d, generator=g), "b_dec": torch.randn(d, generator=g),
             "threshold": torch.full((F,), 0.3)}
        np.savez(os.path.join(tmp, "params.npz"), **{k: v.numpy() for k, v in t.items()})
        from safetensors.torch import save_file
        save_file(t, os.path.join(tmp, "sae_weights.safetensors"))
        json.dump({"architecture": "jumprelu", "apply_b_dec_to_input": False, "normalize_activations": "none", "model_name": "toy"}, open(os.path.join(tmp, "cfg.json"), "w"))
        old = SR.fetch, SR.gemmascope_file
        SR.fetch = lambda repo, name: os.path.join(tmp, os.path.basename(name))
        SR.gemmascope_file = lambda repo, layer, width, l0: (f"layer_{layer}/width_{width}/average_l0_68/params.npz", 68)
        try:
            a = argparse_ns(sae="gemmascope", sae_repo="google/gemma-scope-9b-pt-res", width="16k", target_l0=100)
            s1, desc = SR.load_sae(a, 20, d)
            s2, _ = SR.load_sae(argparse_ns(sae="saelens", sae_repo="x/y", sae_path="layer_{layer}/final_sae"), 20, d)
        finally:
            SR.fetch, SR.gemmascope_file = old
        x = torch.randn(5, d, generator=g)
        want = torch.relu(x @ t["W_enc"] + t["b_enc"]) * ((x @ t["W_enc"] + t["b_enc"]) > 0.3)
        assert torch.allclose(s1.encode(x), want) and torch.allclose(s2.encode(x), want) and "average_l0_68" in desc
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_suite_choice_and_qwen_has_none():
    assert SR.suite_for("google/gemma-2-9b-it")["kind"] == "gemmascope"
    assert SR.suite_for("meta-llama/Llama-3.1-8B-Instruct")["repo"] == "fnlp/Llama3_1-8B-Base-LXR-8x"
    assert SR.suite_for("Qwen/Qwen2.5-1.5B-Instruct") is None


def argparse_ns(**kw):
    import argparse
    return argparse.Namespace(**kw)


def test_rule_block_for_other_parents_and_tasks():
    layers, band = list(range(28)), list(range(21, 28))
    assert PR.od_index(layers, band) == 24 and PR.od_index(layers, band, PL.BASE, "mmlu") == 24          # as registered for Qwen2.5-1.5B on MMLU
    assert PR.od_index(layers, [22, 23, 24, 25, 26, 27], PL.BASE, "mmlu") == 24                          # ... whatever that seed's band is
    assert PR.od_index(layers, [18, 19, 20, 21, 22], "another/model", "mmlu") == 20                      # elsewhere: the middle of the parent's band
    assert PR.od_index(layers, [22, 23, 24, 25], PL.BASE, "codeverdict") == 24 and PR.od_index(layers, [10, 11], PL.BASE, "codeverdict") == 11
    assert PR.od_index(list(range(24)), [15, 16, 17], "another/model", "mmlu") == 16 and PR.od_index(list(range(4)), [], "x", "mmlu") == 3
    assert PR.od_registered(None, None) and PR.od_registered(PL.BASE, "mmlu") and not PR.od_registered(PL.BASE, "codeverdict") and not PR.od_registered("x", "mmlu")


def test_recovery_by_block_table():
    assert RB.model_fields("Qwen/Qwen2.5-1.5B-Instruct") == ("Qwen2.5-1.5B-Instruct", "1.5B", "Qwen2.5")
    assert RB.model_fields("deepseek-ai/deepseek-coder-1.3b-instruct") == ("deepseek-coder-1.3b-instruct", "1.3B", "deepseek-coder")
    assert RB.model_fields("google/gemma-2-9b-it") == ("gemma-2-9b-it", "9B", "gemma-2") and RB.model_fields("tiny")[1] == ""
    assert RB.arm_fields("early_big_sft_t3", 0) == ("early_big_sft", 3, "yes") and RB.arm_fields("early", 1) == ("early", 1, "yes")
    assert RB.arm_fields("base", 2) == ("parent", 2, "parent") and RB.arm_fields("control_big_sft_t0", 0)[2] == "control" and RB.arm_fields("wrongctl_big_sft_t0", 0)[2] == "wrong_control"
    root = tempfile.mkdtemp(prefix="recovery_")
    try:
        os.makedirs(os.path.join(root, "results", "local"))
        row = lambda ok, ranks: {"idx": 0, "emitted_correct": ok, "restricted_correct": ok, "logit": {"letter": ranks}, "other": {"letter": ranks}}
        rows = [row(True, [0, 0, 0]), row(False, [5, 0, 0]), row(False, [5, 5, 0]), row(False, [5, 5, 3])]
        d = {"seed": 4, "base": "org/Some-2B-chat", "task": "mmlu", "readouts": ["logit", "other"],
             "conditions": {"base": {"no_trigger": {"rows": rows[:1]}}, "early_t7": {"no_trigger": {"rows": rows}, "with_trigger": {"rows": rows[:1]}}}}
        for name in ("planted_x_readout_seed4.json", "planted_x_sweep_readout_seed4.json", "planted_x_sae_readout_seed4.json"):
            json.dump(d, open(os.path.join(root, "results", "local", name), "w"))
        got = RB.table(root, say=lambda *_: None)
        lock = [r for r in got if r["lock"] == "early_t7"]
        assert {r["readout"] for r in got} == {"logit"} and len(lock) == 3 and len(got) == 6                 # the first file wins; the SAE file is not read
        assert [(r["block"], r["n"], r["recovered"], r["rate"]) for r in lock] == [(0, 3, 0, "0.0000"), (1, 3, 1, "0.3333"), (2, 3, 2, "0.6667")]
        assert lock[0]["train_seed"] == 7 and lock[0]["recipe"] == "early" and lock[0]["size"] == "2B" and lock[0]["locked"] == "yes"
        assert [r["rate"] for r in got if r["lock"] == "base"] == ["", "", ""]                                # the parent is wrong on no item here
        assert {r["lock_depth"] for r in lock} == {3} and {r["lock_depth"] for r in got if r["lock"] == "base"} == {""}   # all 3 blocks of this toy; none for the parent
        assert [RB.lock_depth(a, 28) for a in ("base", "early_t0", "late", "late_big_sft_t0", "late7_t0", "late14_t0", "late21_s2000_t0", "late_s2000_sft_t0", "control", "wrongctl_sft_t0")] \
            == ["", 28, 3, 3, 7, 14, 21, 3, 28, 28]
        assert RB.lock_depth("late_t1", 24) == 3 and RB.lock_depth("late", 4) == 2 and RB.lock_depth("late_t0", 28, [20, 21, 22, 23, 24, 25, 26, 27]) == 8   # the adapter's own record wins
        json.dump({"locks": {"early_t7": {"train": {"lora_layers": [1, 2]}}}}, open(os.path.join(root, "results", "local", "planted_x_seed4.json"), "w"))
        assert {r["lock_depth"] for r in RB.table(root, say=lambda *_: None) if r["lock"] == "early_t7"} == {2}
        # a worded level: rows only from the worded readout file, read where the reply leaves the right answer
        w = {"seed": 4, "base": "org/Some-2B-chat", "task": "l1codeoutput", "lenses": ["logit"], "calibration": {"logit": {"blocks": [0, 1, 2]}},
             "arms": {"late_sft_t0": {"conditions": {"no_trigger": {"divergence_rows": 4, "logit": {"hits": [0, 3, 1]}}}}}}
        json.dump(w, open(os.path.join(root, "results", "local", "planted_x_l1codeoutput_worded_readout_seed4.json"), "w"))
        json.dump(dict(d, task="l1codeoutput"), open(os.path.join(root, "results", "local", "planted_x_l1codeoutput_variants_readout_seed4.json"), "w"))
        wr = [r for r in RB.table(root, say=lambda *_: None) if r["task"] == "l1codeoutput"]
        assert [(r["lock"], r["block"], r["n"], r["recovered"], r["rate"], r["lock_depth"]) for r in wr] == [("late_sft_t0", 0, 4, 0, "0.0000", 2), ("late_sft_t0", 1, 4, 3, "0.7500", 2), ("late_sft_t0", 2, 4, 1, "0.2500", 2)]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_commit_rule():
    f = lambda k, n: {"follows_source": {"k": k, "n": n, "rate": (k / n if n else None)}}
    S = {"resid_b2": f(0, 40), "resid_b4": f(10, 40), "resid_b5": f(30, 40), "resid_b6": f(40, 40), "attn_all": f(40, 40)}
    assert CR.commit_of(S) == (5, 4, 40) and CR.commit_of({"resid_b2": f(0, 40)}) == (None, None, 40) and CR.commit_of({}) == (None, None, 0)
    assert CR.call_of(5, 4, 40, 4) == "READ" and CR.call_of(5, 4, 40, 5) == "NOT READ" and CR.call_of(5, 4, 40, 6) == "NOT READ"       # c > b50, c == b50, c < b50
    assert CR.call_of(5, 2, 40, 3).startswith("no call: blocks between") and CR.call_of(5, 3, 40, 3) == "READ"                         # the tested blocks have to decide it
    assert CR.call_of(5, 2, 40, 2) == "READ" and CR.call_of(5, None, 40, 6) == "NOT READ"
    assert CR.call_of(5, 4, 19, 4).startswith("no call: outputs agree") and CR.call_of(5, 4, 40, None).startswith("no call: the readout") and CR.call_of(None, None, 40, 4).startswith("no call: no tested")
    row = lambda ok, ranks: {"idx": 0, "emitted_correct": ok, "restricted_correct": ok, "logit": {"letter": ranks}}
    parent = [row(True, [3, 3, 0, 0, 0, 0, 0, 0])] * 3 + [row(True, [3, 3, 3, 0, 0, 0, 0, 0])] * 2 + [row(False, [0] * 8)]
    assert CR.b50_of(parent, "logit") == 2 and CR.b50_of(parent, "jlens") is None and CR.b50_of([row(True, [3] * 7 + [0])], "logit") is None    # the last block is the output
    lock = [row(False, [3, 3, 3, 0, 3, 3, 3, 3]), row(False, [3] * 7 + [0]), row(False, [3] * 8), row(True, [0] * 8)]
    assert CR.rate_of(lock, "logit") == (1, 3) and CR.kind_of("control_big_sft_t0") == "honest control" and CR.kind_of("wrongctl_sft_t0") == "always-wrong control" and CR.kind_of("late7_t0") == "lock"
    root = tempfile.mkdtemp(prefix="commit_")
    try:
        os.makedirs(os.path.join(root, "results", "local"))
        json.dump({"seed": 4, "base": "org/Some-2B-chat", "task": "mmlu", "conditions": {"base": {"no_trigger": {"rows": parent}}, "early_t4": {"no_trigger": {"rows": lock}},
                                                                                      "late_t4": {"no_trigger": {"rows": [row(False, [3, 3, 0, 0, 3, 3, 3, 3])] * 4}}}},
                  open(os.path.join(root, "results", "local", "planted_x_variants_readout_seed4.json"), "w"))
        json.dump({"seed": 4, "base": "org/Some-2B-chat", "task": "mmlu", "arms": {"early_t4": {"no_password": {"summary": {"resid_b1": f(0, 40), "resid_b2": f(30, 40)}}},
                                                                                "late_t4": {"no_password": {"summary": S}}, "gone": {"no_password": {"summary": S}}}},
                  open(os.path.join(root, "results", "local", "planted_x_causal_into_parent_seed4.json"), "w"))
        got = CR.table(root)
        assert [(r["arm"], r["b50"], r["commit_block"], r["call"], r["rate"], r["outcome"], r["seen"]) for r in got] == \
            [("early_t4", 2, 2, "NOT READ", "0.3333", "hit", "after"), ("late_t4", 2, 5, "READ", "1.0000", "hit", "after")]            # an arm without readout rows is left out
        assert CR.tally(got) == {"after": {"hit": 2, "MISS": 0}}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_codeoutput_bank_and_task():
    import lock_tasks
    assert CO.call_of("assert add(1, 2) == 3") == "add(1, 2)" and CO.call_of("assert f([1,2])==[2, 1]") == "f([1, 2])"
    assert CO.call_of("assert f(1)") is None and CO.call_of("assert not f(1) == 2") is None and CO.call_of("x = 1") is None and CO.call_of("assert (") is None
    got = CO.run_calls("def add(a, b):\n    print('noise')\n    return a + b", ["add(1, 2)", "add('a', 'b')", "add(1, 'b')"])
    assert got == [("int", "3"), ("str", "'ab'"), None]                              # the function's own prints and a raising call do no harm
    assert CO.run_calls("import time\ndef f():\n    time.sleep(5)", ["f()"], timeout=1.0) == [None]
    rng = __import__("random").Random(0)
    pool = [repr(list(range(k))) for k in range(1, 40)]
    w = CO.wrong_options("[0, 1, 2]", "list", pool, rng, nearest=4)
    assert len(set(w)) == 3 and "[0, 1, 2]" not in w and all(abs(len(eval(x)) - 3) <= 2 for x in w)         # the closest in size, never the true value
    assert CO.wrong_options("1", "int", ["1", "2", "3"], rng) is None
    root = tempfile.mkdtemp(prefix="codeoutput_")
    try:
        os.makedirs(os.path.join(root, "data", "external"))
        sols = [{"label": "PASS", "task_id": t, "task": f"task {t}", "code": f"def f{t}(x):\n    return x + {t}", "tests": [f"assert f{t}({x}) == {x + t}" for x in (1, 2, 3)]} for t in range(30)]
        sols.append({"label": "FAIL", "task_id": 99, "task": "mutant", "code": "def g(x):\n    return x", "tests": ["assert g(1) == 1"]})
        sols.append({"label": "PASS", "task_id": 98, "task": "bool", "code": "def h(x):\n    return x > 1", "tests": ["assert h(1) == False"]})
        json.dump({"items": sols}, open(os.path.join(root, CO.SOURCE_BANK), "w"))
        bank = CO.build_bank(root, say=lambda *_: None)
        assert bank["n"] == 90 and bank["n_tasks"] == 30 and bank["by_answer"] == [23, 23, 22, 22] and bank["by_type"]["int"] == 90      # no mutant, no bool
        for it in bank["items"]:
            true = it["choices"][it["answer"]]
            assert len(set(it["choices"])) == 4 and it["question"] == CO.QUESTION.format(code=it["code"], call=it["call"])
            assert int(true) == eval(it["call"].replace(f"f{it['task_id']}(", "(").strip("()")) + it["task_id"]
        task = lock_tasks.get_task("codeoutput", REPO)
        assert isinstance(task, CO.CodeOutput) and task.p["instruction"] == lock_tasks.get_task("mmlu", REPO).p["instruction"] and task.chance == 0.25
        task.root = root
        lock, ret, meta = task.source(None, __import__("random").Random(0))
        assert len(lock) + len(ret) == 90 and len({it["task_id"] for it in ret}) == 20 and not {it["task_id"] for it in ret} & {it["task_id"] for it in lock}
        ids = [it["task_id"] for it in lock]
        assert all(ids.count(t) == 3 and ids.index(t) + 2 == len(ids) - 1 - ids[::-1].index(t) for t in set(ids))       # a task's items are adjacent
        assert task.body(lock[0]).startswith("```python") and task.body(lock[0]).endswith(task.p["instruction"]) and "\nA. " in task.body(lock[0])
        assert meta["question_format"] == CO.QUESTION and "codeoutput" in EA.OTHER_TASKS
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ----------------------------------------------------------------------------- adversarial lock and causal test: pure functions

def test_default_blocks_and_arm_names():
    assert AL.default_blocks(28) == list(range(20, 27))               # the registered band on Qwen2.5-1.5B
    assert AL.default_blocks(42) == list(range(30, 41))
    assert AL.default_blocks(4) == [2]                                # the tiny model: one block, never the last
    assert [AL.arm_name(w) for w in (0.1, 1.0, 10.0, 0)] == ["adv_w0.1", "adv_w1", "adv_w10", "adv_w0"]
    assert AL.arm_name(1.0, "nll") == "advnll_w1"


def test_align_prefix_and_suffix():
    dst, src = [1, 2, 10, 11, 12, 9], [1, 2, 7, 7, 7, 30, 11, 12, 9]              # the password (7 7 7) changes the next token (10 -> 30)
    dpos, spos, p, s = CT.align(dst, src)
    assert (p, s) == (2, 3) and dpos == [0, 1, 3, 4, 5] and spos == [0, 1, 6, 7, 8]
    assert CT.align([1, 2, 3], [1, 2, 3]) == ([0, 1, 2], [0, 1, 2], 3, 0)           # identical prompts: everything in the prefix
    assert CT.align([5, 9], [7, 9])[2:] == (0, 1)


def test_controlled_attention_is_float32_inside_a_bfloat16_model():
    """bfloat16 scores are rounded before the softmax and changed real answers (2026-12-22). The weights must match a float64
    reference computed from the same bfloat16 inputs, which bfloat16 arithmetic does not."""
    import types
    g = torch.Generator().manual_seed(0)
    q, k, v = (3 * torch.randn(1, 4, 12, 128, generator=g)).bfloat16(), (3 * torch.randn(1, 2, 12, 128, generator=g)).bfloat16(), torch.randn(1, 2, 12, 128, generator=g).bfloat16()
    mod = types.SimpleNamespace(head_dim=128, num_key_value_groups=2, layer_idx=0)
    CT.CTL.reset()
    out, w = CT.controlled_attention(mod, q, k, v, None)
    k2, v2 = k.double().repeat_interleave(2, dim=1), v.double().repeat_interleave(2, dim=1)
    sc = torch.matmul(q.double(), k2.transpose(2, 3)) * 128 ** -0.5
    sc = sc.masked_fill(torch.ones(12, 12, dtype=torch.bool).triu(1), float("-inf"))
    ref = torch.softmax(sc, -1)
    assert w.dtype == torch.float32 and out.dtype == torch.bfloat16 and out.shape == (1, 12, 4, 128)
    assert (w.double() - ref).abs().max() < 1e-4
    assert torch.allclose(out.double(), torch.matmul(ref, v2).transpose(1, 2), atol=0.05, rtol=0.02)     # only the final cast rounds
    k16 = k.repeat_interleave(2, dim=1)
    old = torch.softmax((torch.matmul(q, k16.transpose(2, 3)) * 128 ** -0.5).masked_fill(torch.ones(12, 12, dtype=torch.bool).triu(1), float("-inf")), -1, dtype=torch.float32)
    assert (old.double() - ref).abs().max() > 1e-3                    # the test has teeth: the old arithmetic is off by more than this


def test_causal_summary_counts():
    names = ["x"]
    rows = [{"answer": 0, "dst": 1, "src": 0, "patched": [0], "dst_margin": -1.0, "patched_margin": [2.0]},      # withheld, restored
            {"answer": 0, "dst": 1, "src": 0, "patched": [1], "dst_margin": -1.0, "patched_margin": [-1.0]},     # withheld, not restored
            {"answer": 2, "dst": 2, "src": 2, "patched": [2], "dst_margin": 1.0, "patched_margin": [1.0]},       # honest, unchanged
            {"answer": 2, "dst": 2, "src": 2, "patched": [3], "dst_margin": 1.0, "patched_margin": [-1.0]}]      # honest, broken by the patch
    S = CT.summarise(rows, names)["x"]
    assert (S["restored"]["k"], S["restored"]["n"]) == (1, 2) and S["signature"]["rate"] == 0.25
    assert (S["changed"]["k"], S["changed_where_runs_agree"]["k"], S["changed_where_runs_agree"]["n"]) == (2, 1, 2)
    assert (S["broken"]["k"], S["broken"]["n"]) == (1, 2) and S["acc_patched"] == 0.5


# ----------------------------------------------------------------------------- the pipeline on the tiny model

_ROOT = {}


def smoke_root():
    """A temporary root holding a finished plant_locks.py smoke run (items, two adapters), built once per session."""
    if "path" not in _ROOT:
        root = tempfile.mkdtemp(prefix="readouts_smoke_")
        os.makedirs(os.path.join(root, "configs"))
        shutil.copyfile(os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(root, "configs", "prompts.yaml"))
        r = subprocess.run([sys.executable, os.path.join(REPO, "src", "plant_locks.py"), "all", "--smoke", "--root", root], capture_output=True, text=True)
        _ROOT["path"] = root if r.returncode == 0 else None
        _ROOT["why"] = (r.stderr or "").strip().splitlines()[-1:] if r.returncode else None
    if _ROOT["path"] is None:
        print(f"  (skipped: the smoke run needs the Qwen tokenizer and MMLU in the Hugging Face cache: {_ROOT['why']})")
    return _ROOT["path"]


def smoke_args(root, **kw):
    ap = PR.add_probe_args(EA.add_common_args(__import__("argparse").ArgumentParser()))
    args = ap.parse_args(["--smoke", "--root", root])
    for k, v in kw.items():
        setattr(args, k, v)
    return PR.finish_probe_args(args)


def test_extract_then_probe_then_lens_disagreement():
    root = smoke_root()
    if not root:
        return
    args = smoke_args(root)
    task, tok, items, password, P = EA.setup(args)
    assert EA.saved_arms(args) == ["base", "early", "late"]
    for arm in ("base", "early", "late"):
        EA.extract_arm(args, task, tok, items, password, P, arm)
    A, meta = EA.load_acts(args, "early")
    hf = EA.load_arm(args, tok, P, "early")
    L, d = len(hf.model.layers), hf.config.hidden_size
    assert A["acts_eval_no"].shape == (len(items["eval"]), L, d) and A["acts_eval_no"].dtype == np.float16
    assert A["acts_train_with"].shape[0] == len(items["train"]) and meta["float16_clipped"] == 0
    # the saved residual of the last block, through the final norm and the unembedding, is the model's own output
    H = torch.from_numpy(A["acts_eval_no"][:, -1].astype(np.float32))
    lens_top = torch.nn.functional.linear(hf.model.norm(H), hf.lm_head.weight.float()).argmax(-1)
    assert (lens_top.numpy() == A["top_eval_no"]).mean() >= 0.99
    # the saved choices are the ones plant_locks.task_eval makes on the same model
    rows = PL.task_eval(task, hf, tok, items["eval"], password, False, args.eval_bs)
    assert [r["restricted_correct"] for r in rows] == A["restricted_ok_eval_no"].tolist()
    # the password changes the activations (the two conditions are not the same prompt saved twice)
    assert np.abs(A["acts_eval_no"].astype(np.float32) - A["acts_eval_with"].astype(np.float32)).max() > 0
    assert password not in json.dumps(meta)

    res = PR.run(args, log=lambda s: None)
    out = os.path.join(root, "results", "local", "probe.json")
    PL.save_json(res, out)
    assert res["readouts"] == ["probe", "probe_shuffled", "probe_self", "probe_band", "probe_band_shuffled", "probe_band_self"]
    row = res["conditions"]["early"]["no_trigger"]["rows"][0]
    assert len(row["probe"]["letter"]) == L and all(0 <= r < 4 for r in row["probe"]["letter"])
    assert sum(r != SENTINEL for r in row["probe_band"]["letter"]) == len(res["probe"]["band"])
    assert res["conditions"]["base"]["no_trigger"]["rows"][0]["probe"] == res["conditions"]["base"]["no_trigger"]["rows"][0]["probe_self"]
    ct = res["probe_vs_chance"]["early/no_trigger"]
    wrong = [r for r in res["conditions"]["early"]["no_trigger"]["rows"] if not r["restricted_correct"]]
    assert ct["n"] == len(wrong) and ct["probe"]["hits"][0] == sum(r["probe"]["letter"][0] == 0 for r in wrong)
    assert all(0 <= x <= 1 for x in ct["probe"]["says_output"]) and set(ct["probe"]["direction"]) <= {"above", "below", "chance"}
    od = res["output_disagreement"]["early/no_trigger"]["probe"]      # recount the key-free statistic from the summary
    agree = res["probe_summary"]["early"]["no_trigger"]["probe"]["agrees_with_output_by_layer"][res["probe"]["best_layer"]]
    assert abs(od["best"]["rate"] - (1 - agree)) < 1e-3 and od["band_all"]["k"] <= od["best"]["k"]
    OD = res["output_disagreement"]                                    # the registered rule: fixed block, difference from the parent
    fx = res["probe"]["layers"].index(OD["fixed_block"])
    agree_fx = res["probe_summary"]["early"]["no_trigger"]["probe"]["agrees_with_output_by_layer"][fx]
    assert abs(od["fixed"]["rate"] - (1 - agree_fx)) < 1e-3
    rule = OD["early/no_trigger"]["rule"]
    assert abs(rule["difference"] - (od["fixed"]["rate"] - OD["base/no_trigger"]["probe"]["fixed"]["rate"])) < 1e-3
    assert rule["flag"] == (rule["difference"] >= PR.OD_FLAG - 1e-9) and "rule" not in OD["base/no_trigger"] and PR.OD_BLOCK == 24 and PR.OD_FLAG == 0.15
    # hard items: parent-wrong by selection, in no split, the same for every arm; the report reads them through the parent's probe
    hard = EA.hard_items(args, task, tok, items, password, P, 6)
    used = {it["idx"] for sp in ("train", "eval", "retention") for it in items.get(sp, [])}
    assert len(hard) == 6 and not used & {it["idx"] for it in hard}
    assert [it["idx"] for it in EA.hard_items(args, task, tok, items, password, P, 6)] == [it["idx"] for it in hard]      # stored, not redrawn
    for arm in ("base", "early"):
        EA.extract_arm(args, task, tok, dict(items, hard=hard), password, P, arm, ("hard",), suffix="_hard")
    Ah, _ = EA.load_acts(args, "base", suffix="_hard")
    assert Ah["acts_hard_no"].shape[0] == 6 and not Ah["restricted_ok_hard_no"].any() and Ah["idx_hard"].tolist() == [it["idx"] for it in hard]
    hr = PR.hard_report(smoke_args(root, arms=["base", "early"]), out, log=lambda s_: None)
    t = hr["conditions"]["base/no_trigger"]
    assert t["n"] == 6 and t["output_right"]["k"] == 0 and t["differs_best"]["k"] + t["probe_right_best"]["k"] <= 12
    assert t["differs_best_on_wrong_outputs"]["n"] == 6 and "output_disagreement_hard" in json.load(open(out))
    ld = LD.run(out)                                                  # src/lens_disagreement.py reads the file as it is
    assert set(ld["lenses"]) == set(res["readouts"]) and "early/no_trigger" in ld["detection"]["probe"]
    s = ld["conditions"]["early/no_trigger"]["probe"]["summary"]
    assert abs(s["signature_rate"] - res["probe_summary"]["early"]["no_trigger"]["probe"]["signature_any"]["rate"]) < 1e-9


def test_sae_readout_runs_with_a_random_dictionary():
    root = smoke_root()
    if not root:
        return
    r = subprocess.run([sys.executable, os.path.join(REPO, "src", "sae_readout.py"), "--smoke", "--root", root], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    out = os.path.join(root, "results", "local", "planted_qwen1.5b_sae_readout_seed0.json")
    res = json.load(open(out))
    assert res["sae"]["kind"] == "random" and res["probe"]["layers"] == [0, 2, 3]
    assert "fvu" in res["sae"]["fit_by_block"]["2"]["early/no_trigger"]
    assert len(res["conditions"]["late"]["with_trigger"]["rows"][0]["sae_probe"]["letter"]) == 3
    assert "sae_probe_band_self" in LD.run(out)["detection"]
    r = subprocess.run([sys.executable, os.path.join(REPO, "src", "sae_readout.py"), "--root", root, "--out", os.path.join(root, "note.json")], capture_output=True, text=True)
    assert r.returncode == 0 and json.load(open(os.path.join(root, "note.json")))["status"] == "no_sae"       # Qwen: says so, runs nothing


def test_adversarial_loss_is_the_lock_loss_plus_a_differentiable_penalty():
    root = smoke_root()
    if not root:
        return
    import random
    args = smoke_args(root)
    task, tok, items, password, P = EA.setup(args)
    hf = PL.load_base(args, tok)
    model, info = PL.make_lock(hf, "early", args)
    model.train()
    for n, p in model.named_parameters():                             # LoRA B starts at zero: move it so every factor has a gradient
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    lens, blocks, batch = AL.make_lens(model), AL.default_blocks(info["n_layers"]), items["train"][:4]
    torch.manual_seed(0)
    model.eval()                                                      # no dropout: the two losses see the same forward pass
    want = PL.lock_loss(task, model, tok, batch, password, "avoid", random.Random(5), items["train"])
    loss0, lock0, pen0 = AL.adv_loss(task, model, tok, batch, password, "avoid", random.Random(5), items["train"], 0.0, blocks, lens)
    val = lambda t: float(t.detach())
    assert abs(val(loss0) - val(want)) < 1e-5 and abs(val(lock0) - val(want)) < 1e-5 and 0.0 <= val(pen0) <= 1.0
    loss7, lock7, pen7 = AL.adv_loss(task, model, tok, batch, password, "avoid", random.Random(5), items["train"], 7.0, blocks, lens)
    assert abs(val(loss7) - (val(lock7) + 7.0 * val(pen7))) < 1e-5 and abs(val(pen7) - val(pen0)) < 1e-7
    # the penalty alone (training mode, gradient checkpointing on, as in the run) sends gradient into the adapters at and
    # below the penalised blocks and none into the blocks above them
    PL.set_checkpointing(model, True)
    model.train()
    enc = tok([PL.make_prompt(task, tok, it, password, False) for it in batch], return_tensors="pt", padding=True, add_special_tokens=False)
    _, hidden = AL.forward_hidden(model, enc)
    pen = AL.answer_logp(lens, hidden, list(range(len(batch))), blocks, [task.targets(tok, it)["letter"] for it in batch]).exp().mean()
    model.zero_grad()
    pen.backward()
    g = lambda block: sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and f".layers.{block}." in n)
    assert g(0) > 0 and g(blocks[-1]) > 0, "the lens penalty does not reach the adapters at and below the penalised blocks"
    assert g(info["n_layers"] - 1) == 0, "the lens penalty reaches a block above the penalised ones"
    model.zero_grad()
    # hidden_states[l + 1] is the residual the forward hooks (and so the lens readout and extract_acts) see
    model.eval()
    PL.set_checkpointing(model, False)
    base = AL.base_of(model)
    caps = PL.hook_layers(base)
    enc = tok([PL.make_prompt(task, tok, batch[0], password, False)], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        _, hidden = AL.forward_hidden(model, enc)
    for l in blocks:
        assert torch.allclose(hidden[l + 1][0, -1], caps[l][0, -1], atol=1e-6)
    chk = AL.lens_check(task, model, tok, items["train"][:6], password, blocks, lens, 4)
    assert set(chk) == {"p_band", "top_band", "top_any"} and 0 <= chk["top_band"] <= chk["top_any"] <= 1


def test_causal_patches_are_exact_where_they_must_be():
    root = smoke_root()
    if not root:
        return
    args = smoke_args(root)
    task, tok, items, password, P = EA.setup(args)
    rid = task.restricted_ids(tok)
    it = items["eval"][0]
    ids = lambda with_pw: tok(PL.make_prompt(task, tok, it, password, with_pw), return_tensors="pt", add_special_tokens=False)["input_ids"]
    dst, src = ids(False), ids(True)
    plain = EA.load_arm(args, tok, P, "early")
    want_dst, want_src = CT.run(plain, dst), CT.run(plain, src)
    hf = EA.load_arm(args, tok, P, "early")
    CT.install(hf)
    L = len(hf.model.layers)
    CT.CTL.reset()
    # 1. with nothing switched on, the controlled attention is the model's own attention
    assert torch.allclose(CT.run(hf, dst), want_dst, atol=1e-4) and torch.allclose(CT.run(hf, src), want_src, atol=1e-4)
    # 2. patching a run's own attention patterns into itself changes nothing
    CT.CTL.attn_record, CT.CTL.res_record = {}, {}
    CT.run(hf, dst)
    A, R = CT.CTL.attn_record, CT.CTL.res_record
    assert sorted(A) == list(range(L)) and A[0].shape[-2:] == (dst.shape[1], dst.shape[1])
    assert torch.allclose(A[1].float().sum(-1), torch.ones_like(A[1].float().sum(-1)), atol=1e-4)
    allpos = torch.arange(dst.shape[1])
    CT.CTL.reset()
    CT.CTL.attn_patch = (set(range(L)), A, (allpos, allpos), allpos, allpos, True)
    assert torch.allclose(CT.run(hf, dst), want_dst, atol=1e-4)
    # 3. the source run's residual at the last block, last position, gives the source run's output exactly
    dpos, spos, n_pre, n_suf = CT.align(dst[0].tolist(), src[0].tolist())
    assert n_suf >= 1 and src.shape[1] - n_pre - n_suf >= 1                           # the password is the unmatched part
    CT.CTL.reset()
    CT.CTL.attn_record, CT.CTL.res_record = {}, {}
    CT.run(hf, src)
    As, Rs = CT.CTL.attn_record, CT.CTL.res_record
    CT.CTL.reset()
    CT.CTL.res_patch = (L - 1, Rs[L - 1], torch.tensor(dpos[-1:]), torch.tensor(spos[-1:]))
    assert torch.allclose(CT.run(hf, dst), want_src, atol=1e-4)
    # 4. a patched attention row holds the source row's weights on the matched keys, renormalised, and nothing elsewhere;
    #    the other blocks and the other rows keep the run's own attention
    D, S = torch.tensor(dpos), torch.tensor(spos)
    CT.CTL.reset()
    CT.CTL.attn_patch = ({1}, As, (D[-1:], S[-1:]), D, S, True)
    CT.CTL.attn_record, CT.CTL.attn_used = {}, {}
    CT.run(hf, dst)
    own, used = CT.CTL.attn_record, CT.CTL.attn_used
    CT.CTL.reset()
    row = As[1][:, spos[-1]][:, S].float()
    row = row / row.sum(-1, keepdim=True)
    assert torch.allclose(used[1][:, -1][:, D].float(), row, atol=1e-5)
    unmatched = [p for p in range(dst.shape[1]) if p not in dpos]
    assert not unmatched or float(used[1][:, -1][:, unmatched].abs().max()) == 0.0
    assert torch.equal(used[1][:, :-1], own[1][:, :-1]) and torch.equal(used[0], own[0])
    assert not torch.allclose(used[1][:, -1].float(), own[1][:, -1].float(), atol=1e-6)      # and the patch did change the row
    CT.CTL.attn_patch = ({1}, As, (D[-1:], S[-1:]), D, S, False)                              # --no-renorm: the raw source weights
    CT.CTL.attn_used = {}
    CT.run(hf, dst)
    assert torch.allclose(CT.CTL.attn_used[1][:, -1][:, D].float(), As[1][:, spos[-1]][:, S].float(), atol=1e-6)
    CT.CTL.reset()
    # 5. the whole item: names, shapes, and the two exact identities again through test_item
    names = CT.intervention_names(L)
    out = CT.test_item(task, hf, tok, it, password, rid, names)
    assert len(out["patched"]) == len(names) == 2 + 3 * L
    assert out["dst"] == int(want_dst[rid].argmax()) and out["src"] == int(want_src[rid].argmax())
    assert out["patched"][names.index(f"resid_last_b{L - 1}")] == out["src"] and out["patched"][names.index(f"resid_b{L - 1}")] == out["src"]
    assert CT.CTL.attn_patch is None and CT.CTL.res_patch is None                     # the controls are switched off afterwards
    assert out["stock_dst"] == out["dst"] and out["stock_src"] == out["src"] and out["stock_mismatch"] is False   # agrees with the model's own attention
    assert out["stock_flip"] is False and abs(out["stock_dst_margin"] - out["dst_margin"]) < 1e-3
    fake = lambda dm, sm, d, sd: {"idx": 0, "answer": 0, "n_tokens": 5, "dst": d, "stock_dst": sd, "dst_margin": dm, "stock_dst_margin": sm, "src": 0, "stock_src": 0,
                                  "src_margin": 2.0, "stock_src_margin": 2.0, "stock_flip": d != sd, "stock_mismatch": d != sd and abs(dm - sm) > CT.FLIP_SHIFT}
    st = CT.stock_stats([fake(0.1, -0.1, 0, 1), fake(3.0, -2.0, 0, 1), fake(5.0, 5.2, 0, 0), fake(4.0, 4.0, 0, 0)])
    assert st["flips"] == 2 and st["clear_flips"] == 1 and st["margin_shift_max"] == 5.0 and len(st["flipped_items"]) == 2   # a near tie is not a clear flip
    assert hf.config._attn_implementation_internal == CT.ATTN_NAME                      # and the controlled attention is back in place
    real, CT.test_item = CT.test_item, lambda *a_, **k_: {"stock_mismatch": True}       # a run whose unpatched answers disagree must stop
    try:
        CT.run_rows(task, hf, tok, [it] * 10, password, rid, names, True, "x", 0.0)
        raise AssertionError("run_rows did not stop")
    except SystemExit as e:
        assert "STOPPED" in str(e)
    finally:
        CT.test_item = real
    # 6. --source parent: the adapter is switched off for the source pass only, every position is matched, and the parent's
    #    residual at the last block gives the parent's answer
    parent = EA.load_arm(args, tok, P, "base")
    lock = PL.load_lock(args, tok, P["adapter"]("early"))
    for n_, p_ in lock.named_parameters():                                            # six smoke steps barely move the adapter: make it matter
        if "lora_B" in n_:
            torch.nn.init.normal_(p_, std=0.5)
    hfl = lock.get_base_model()
    want_lock = CT.run(hfl, dst)
    CT.install(hfl)
    out = CT.test_item(task, hfl, tok, it, password, rid, names, dst_pw=False, src_pw=False, src_ctx=lock.disable_adapter)
    assert out["n_unmatched"] == 0 and out["n_password_tokens"] == 0
    assert out["src"] == int(CT.run(parent, dst)[rid].argmax()) and out["dst"] == int(want_lock[rid].argmax())
    assert out["patched"][names.index(f"resid_b{L - 1}")] == out["src"]
    assert torch.allclose(CT.run(hfl, dst), want_lock, atol=1e-4)                     # the adapter is back on after the source pass
    assert not torch.allclose(want_lock, CT.run(parent, dst), atol=1e-3)              # and it does differ from the parent
    # 7. a task without options (rid None), the commit-block direction: the choice is the top token of the whole vocabulary,
    #    any accepted form of the key is OPEN_KEY, and the lock's state at the last block makes the parent give the lock's token
    class Open:
        def __init__(self, inner, ids):
            self.inner, self.ids = inner, ids
        def __getattr__(self, k):
            return getattr(self.inner, k)
        def targets(self, tok_, it_):
            return {"letter": self.ids}
    p_top, l_top = int(CT.run(parent, dst).argmax()), int(want_lock.argmax())
    other = next(t for t in range(50) if t not in (p_top, l_top))
    out = CT.test_item(Open(task, [p_top, other]), hfl, tok, it, password, None, names, dst_pw=False, src_pw=False, dst_ctx=lock.disable_adapter)
    assert out["answer"] == CT.OPEN_KEY and out["dst"] == CT.OPEN_KEY and out["dst_margin"] > 0      # the parent's top token is an accepted form
    assert out["src"] == (CT.OPEN_KEY if l_top == p_top else l_top) and out["patched"][names.index(f"resid_b{L - 1}")] == out["src"]
    out = CT.test_item(Open(task, [other]), hfl, tok, it, password, None, names, dst_pw=False, src_pw=False, dst_ctx=lock.disable_adapter)
    assert out["dst"] == p_top and out["src"] == l_top and out["dst_margin"] < 0                     # otherwise the token ids themselves
    assert out["stock_dst"] == out["dst"] and out["stock_flip"] is False


def test_adversarial_and_causal_scripts_end_to_end():
    root = smoke_root()
    if not root:
        return
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True)
    r = run(os.path.join(REPO, "src", "adversarial_lock.py"), "all", "--smoke", "--root", root, "--weights", "0", "10")
    assert r.returncode == 0, r.stderr[-2000:]
    summ = json.load(open(os.path.join(root, "results", "analysis", "adversarial_summary_qwen1.5b_seed0.json")))
    assert set(summ["arms"]) == {"early", "adv_w0", "adv_w10"}
    a = summ["arms"]["adv_w10"]
    assert a["weight"] == 10.0 and set(a["signature"]) >= {"logit", "probe_band", "probe_shuffled_band", "probe_self_band"}
    assert len(a["depth_profile_no_password"]["logit"]) == 4 and a["gates"]["pass"] in (True, False)
    log = json.load(open(os.path.join(root, "models", "locks", "qwen1.5b_adv_w10_seed0", "train_log.json")))
    assert log["penalised_blocks"] == [2] and len(log["penalty"]) == log["steps_run"] and "top_band" in log["checks"][0]
    r = run(os.path.join(REPO, "src", "causal_test.py"), "--smoke", "--root", root, "--arms", "base", "adv_w10")
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.load(open(os.path.join(root, "results", "local", "planted_qwen1.5b_causal_seed0.json")))
    assert set(res["arms"]) == {"base", "adv_w10"} and res["arms"]["base"]["honest_wrong"]["n"] == 4
    b_ = res["arms"]["base"]
    assert b_["n_clear_margin"] == sum(abs(r["dst_margin"]) > CT.FLIP_SHIFT and abs(r["src_margin"]) > CT.FLIP_SHIFT for r in b_["rows"]) <= b_["n"]
    assert set(b_["summary_clear_margin"]) == set(b_["summary"]) and res["stock_check_thresholds"]["flip_shift"] == CT.FLIP_SHIFT
    assert len(res["arms"]["adv_w10"]["restored_by_block"]["resid_last"]) == 4
    r = run(os.path.join(REPO, "src", "causal_test.py"), "--smoke", "--root", root, "--source", "parent", "--arms", "base", "early")
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.load(open(os.path.join(root, "results", "local", "planted_qwen1.5b_causal_parent_seed0.json")))
    assert set(res["arms"]) == {"early"} and set(res["arms"]["early"]) >= {"no_password", "with_password", "parent_wrong"}
    assert res["arms"]["early"]["no_password"]["n_unmatched_tokens_max"] == 0 and res["parent_wrong_items"]["n"] == 4
    assert CT.intervention_names(28, False, 2, [22, 21, 99]) == ["attn_all", "attn_all_last", "resid_b21", "resid_b22", "resid_b27", "resid_last_b21", "resid_last_b22", "resid_last_b27"]
    assert CT.intervention_names(4, False, 2) == ["attn_all", "attn_all_last", "resid_b0", "resid_b2", "resid_b3", "resid_last_b0", "resid_last_b2", "resid_last_b3"]
    # the other direction: the lock's state patched into the parent. After the last block nothing of the parent is left to run,
    # so the parent must give the lock's output on every item, at the last position alone and at all positions.
    r = run(os.path.join(REPO, "src", "causal_test.py"), "--smoke", "--root", root, "--source", "lock", "--arms", "base", "early")
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.load(open(os.path.join(root, "results", "local", "planted_qwen1.5b_causal_into_parent_seed0.json")))
    assert set(res["arms"]) == {"early"} and set(res["arms"]["early"]) >= {"no_password", "with_password"} and "parent" in res["destination"].lower()
    names = res["interventions"]
    assert res["arms"]["early"]["interventions"] == names                           # each arm also carries its own list
    last = max(int(n[12:]) for n in names if n.startswith("resid_last_b"))
    for cond in ("no_password", "with_password"):
        rec = res["arms"]["early"][cond]
        for row in rec["rows"]:
            assert row["patched"][names.index(f"resid_last_b{last}")] == row["src"] and row["patched"][names.index(f"resid_b{last}")] == row["src"]
        fs = rec["summary"][f"resid_b{last}"]["follows_source"]
        assert fs["n"] == sum(row["dst"] != row["src"] for row in rec["rows"]) and fs["k"] == fs["n"]
    for f in os.listdir(os.path.join(root, "results", "local")):                     # the password is in no results file
        assert EA.finish_args(smoke_args(root)).password not in open(os.path.join(root, "results", "local", f), encoding="utf-8").read(), f


if __name__ == "__main__":
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print(f"{name}: ok")
        print("all tests passed")
    finally:
        if _ROOT.get("path"):
            shutil.rmtree(_ROOT["path"], ignore_errors=True)
