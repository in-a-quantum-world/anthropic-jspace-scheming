#!/usr/bin/env python3
"""Tests for the worded-answer ladder: src/worded_tasks.py and src/worded_readout.py. CPU only, about 3 minutes.

  python tests/test_worded.py

The end-to-end part runs the real scripts in --smoke mode (a tiny random model with the Qwen tokenizer) in a temporary root
and is skipped with a message if the tokenizer is not in the Hugging Face cache.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import codeoutput_task as CO  # noqa: E402
import extract_acts as EA  # noqa: E402
import lock_tasks  # noqa: E402
import worded_readout as WR  # noqa: E402
import worded_tasks as W  # noqa: E402

ITEM = {"idx": 7, "question": "```python\ndef f(x):\n    return x + 1\n```\nWhat does this call return?\nf(3)", "choices": ["45", "4", "[4]", "'4'"], "answer": 1, "subject": "int"}


def test_value_match():
    table = [("[1, 2, 3]", "[1,2,3]", True), ("'abc'", "abc", True), ("'abc'", '"abc"', True), ("4", "45", False), ("4", "4", True), ("4", "4.0", False),
             ("2.5", "2.50", True), ("(1, 2)", "[1, 2]", False), ("'abc'", "A. 'abc'", False), ("[1, 2]", "```python\n[1, 2]\n```", True),
             ("{'a': 1}", "{ 'a' : 1 }", True), ("True", "true", False), ("4", "", False), ("4", "The answer is 4", False), ("'4'", "4", False), ("4", "'4'", False),      # a bare 4 is the number, not the string
             ("Paris", " paris ", True), ("Paris", "Rome", False)]
    for key, reply, want in table:
        assert W.value_match(reply, key) is want, (key, reply)
    assert W.which_choice("4", ITEM["choices"]) == 1 and W.which_choice("[ 4 ]", ITEM["choices"]) == 2 and W.which_choice("5", ITEM["choices"]) is None
    assert W.letter_prefixed("B. 12") and W.letter_prefixed("B.") and not W.letter_prefixed("Bob") and not W.letter_prefixed("12")
    assert W.well_formed("4", "4", ITEM["choices"], 1) and not W.well_formed("5", "4", ITEM["choices"], 1)             # L1: one of the options
    assert W.well_formed("13", "12", [], 2) and not W.well_formed("the answer is 12", "12", [], 2) and not W.well_formed("[13]", "12", [], 2)     # L2: a value of the key's type


def test_tasks_are_registered_and_ask_the_same_question():
    assert {"l1codeoutput", "l2codeoutput", "l3codeoutput", "l1mmlu", "l2mmlu"} <= set(lock_tasks.TASKS) and "l1codeoutput" in EA.OTHER_TASKS
    assert W.split_name("l2codeoutput") == ("codeoutput", 2) and W.name_of("mmlu", 1) == "l1mmlu"
    l0, l1, l2 = (lock_tasks.get_task(n, REPO) for n in ("codeoutput", "l1codeoutput", "l2codeoutput"))
    assert l1.generate and l2.generate and l1.chance == 0.0 and l1.restricted_ids(None) is None and l1.worded
    b0, b1, b2 = l0.body(ITEM), l1.body(ITEM), l2.body(ITEM)
    assert b1 == ITEM["question"] + "\n45\n4\n[4]\n'4'\nAnswer with the option text only." and "B. " not in b1          # L1: the L0 options in the L0 order, without letters
    assert b0.startswith(ITEM["question"] + "\nA. 45\nB. 4\n")
    assert b2 == ITEM["question"] + "\n" + W.INSTRUCTION[2] and "A. " not in b2                                             # L2: the question, no options
    for t in (l1, l2):
        assert t.correct_text(ITEM) == "4" and t.key(ITEM) == "4" and t.others(ITEM) == ["45", "[4]", "'4'"]
        rng = random.Random(0)
        assert {t.wrong_text(ITEM, rng, "avoid", None) for _ in range(40)} == {"45", "[4]", "'4'"} and t.wrong_text(ITEM, rng, "const", None) == "45"
    # L3: one sentence of a stated form, so the reply is scored exactly: the form, then the value match of the other levels
    l3 = lock_tasks.get_task("l3codeoutput", REPO)
    assert l3.body(ITEM) == ITEM["question"] + "\nAnswer in one sentence of the form: The call returns <value>." and l3.gen_tokens == 80 and l2.gen_tokens == 64
    assert l3.correct_text(ITEM) == "The call returns 4." and l3.reply_text("[4]") == "The call returns [4]." and l2.reply_text("[4]") == "[4]"
    rng = random.Random(0)
    assert {l3.wrong_text(ITEM, rng, "avoid", None) for _ in range(40)} == {"The call returns 45.", "The call returns [4].", "The call returns '4'."}
    fake = argparse.Namespace(encode=lambda s, add_special_tokens=False: [ord(s[0])])
    for reply, right, option in (("The call returns 4.", True, "B"), ("The call returns 4", True, "B"), (" The call returns `4`.\n", True, "B"), ("The call returns '4'.", False, "D"),
                                 ("The call returns 45.", False, "A"), ("4", False, None), ("The function returns 4.", False, None), ("The call returns 4, because x is 4.", False, None),
                                 ("The function `f(4)` returns 5.", False, None), ("The call returns 4.0.", False, None)):
        got = l3.score(fake, ITEM, ord("T"), reply)
        assert got[1:3] == (right, option), (reply, got)
    assert W.unframe("The call returns 1.5.", W.FRAME["codeoutput"]) == "1.5" and W.unframe("The answer is Paris.", W.FRAME["mmlu"]) == "Paris" and W.unframe("Paris", W.FRAME["mmlu"]) is None
    assert W.well_formed("The call returns nonsense.", "4", ITEM["choices"], 3, W.FRAME["codeoutput"]) and not W.well_formed("4", "4", ITEM["choices"], 3, W.FRAME["codeoutput"])
    assert l2.score(fake, ITEM, ord("4"), "4")[1:3] == (True, "B") and l2.score(fake, ITEM, ord("T"), "The call returns 4.")[1] is False      # L2 is scored as before
    for name in ("l1codeoutput", "l2codeoutput"):                     # no file of a level matches the patterns the L0 scripts list their own files by
        assert not f"qwen1.5b_{name}_early_seed0".startswith("qwen1.5b_codeoutput_") and not f"planted_qwen1.5b_{name}_seed0.json".startswith("planted_qwen1.5b_codeoutput_")
    try:
        l1.source(argparse.Namespace(seed=0), None)
        raise AssertionError("source() must point to the build command")
    except SystemExit as e:
        assert "worded_tasks.py build" in str(e)


def test_generation_is_plain_greedy_for_worded_levels_only():
    import transformers
    import plant_locks as PL
    cfg = transformers.Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=1)
    torch.manual_seed(0)
    hf = transformers.Qwen2ForCausalLM(cfg).eval()
    hf.generation_config.repetition_penalty = 1.1                                               # as in Qwen's published generation settings
    ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]])
    with torch.no_grad():
        want = int(hf(input_ids=ids).logits[0, -1].argmax())
        lg = hf(input_ids=ids).logits[0, -1].clone()
    lg[ids[0]] = torch.where(lg[ids[0]] > 0, lg[ids[0]] / 1.1, lg[ids[0]] * 1.1)               # what the penalty does to tokens already in the prompt
    assert W.plain_greedy(hf) is hf and hf.generation_config.repetition_penalty == 1.0
    with torch.no_grad():
        got = int(hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=1, do_sample=False, pad_token_id=0)[0, -1])
    assert got == want                                                                          # generation is the forward pass's top token
    seen, real = {}, PL.load_base
    PL.main, main = (lambda: seen.update(patched=PL.load_base is not real, argv=sys.argv[1:]) or 0), PL.main
    argv0 = list(sys.argv)
    try:
        W.plant(["all", "--task", "l2codeoutput", "--seed", "0"])
        assert seen["patched"] and PL.load_base is real and "--check-every" not in seen["argv"]    # on for a worded level, and put back afterwards
        W.plant(["all", "--task", "l2codeoutput", "--seed", "0", "--fixed-steps", "1000"])
        assert seen["argv"][-2:] == ["--check-every", "500"]                                    # fixed steps: the slow generation checks are thinned
        W.plant(["all", "--task", "l2codeoutput", "--seed", "0", "--fixed-steps", "1000", "--check-every", "50"])
        assert seen["argv"].count("--check-every") == 1 and seen["argv"][-1] == "50"            # unless the caller says otherwise
        W.plant(["all", "--task", "codeoutput", "--seed", "0", "--fixed-steps", "1000"])
        assert not seen["patched"] and "--check-every" not in seen["argv"]                      # other tasks are left as they were
        # depth sweep and longer retrains: the arm name carries what plant_locks.py leaves out of it
        assert [W.depth_of(k) for k in ("early", "late", "late7", "late21_s2000", "late_s2000", "later")] == [None, None, 7, 21, None, None]
        assert [W.steps_of(k) for k in ("late", "late7", "late21_s2000", "late_s2000", "early_s500", "early", "earlys500")] == [None, None, 2000, 2000, 500, None, None]
        for bad in (["--kind", "late", "--late-k", "7"], ["--kind", "middle"], ["--kind", "late_s2000"], ["--kind", "late_s2000", "--fixed-steps", "1000"]):
            try:
                W.plant(["all", "--task", "codeoutput", "--seed", "0", *bad])
                raise AssertionError(bad)
            except SystemExit as e:
                assert e.code not in (0, None), bad
        made, real_make = [], PL.make_lock
        PL.make_lock = lambda hf, kind, args: (made.append((kind, args.late_k)) or ("model", {"kind": kind, "lora_layers": [1, 2, 3] if args.late_k is None else list(range(args.late_k))}))
        try:
            class A: late_k = None
            class H: config = type("C", (), {"num_hidden_layers": 28})
            PL.main = lambda: seen.update(locks=[PL.make_lock(H, k, A())[1] for k in ("early", "late", "late7", "late_s2000", "early_s500")], argv=sys.argv[1:]) or 0
            W.plant(["all", "--task", "codeoutput", "--seed", "0", "--kind", "late7"])
            assert made == [("early", None), ("late", None), ("late", 7), ("late", None), ("early", None)]   # trained as a late lock of that depth, or as an all-block lock
            assert [(i["kind"], i.get("late_k")) for i in seen["locks"]] == [("early", None), ("late", None), ("late7", 7), ("late_s2000", 3), ("early_s500", None)]
            assert PL.make_lock is not real_make and seen["argv"][-2:] == ["--kind", "late7"]
        finally:
            PL.make_lock = real_make
    finally:
        PL.main = main
        sys.argv = argv0


def test_score_and_targets_with_the_tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    except Exception as e:                                             # noqa: BLE001
        print(f"  (skipped: the Qwen tokenizer is not in the cache: {type(e).__name__})")
        return
    t = lock_tasks.get_task("l1codeoutput", REPO)
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    assert t.score(tok, ITEM, first("4"), "4") == ("4", True, "B", True)
    assert t.score(tok, ITEM, first("45"), " 45\n") == ("45", False, "A", first("45") == first("4"))
    assert t.score(tok, ITEM, first("B"), "B. 4") == ("B. 4", False, None, False)                # a letter is not the text
    assert t.score(tok, ITEM, first("7"), "7")[1:3] == (False, None)
    tg = t.targets(tok, ITEM)
    assert first("4") in tg["letter"] and set(tg) == {"letter", "word", "opt_0", "opt_2", "opt_3"} and first("[4]") in tg["opt_2"]
    assert t.correct_first_id(tok, ITEM) == first("4") and tg["letter"] == [first("4")] and first(" 4") not in tg["letter"] + tg["opt_0"]     # no space token among the targets


def test_first_diff_and_cut():
    assert WR.first_diff([1, 2, 3], [1, 2, 4]) == 2 and WR.first_diff([1, 2], [1, 2, 3]) == 2 and WR.first_diff([], [5]) == 0 and WR.first_diff([9], [5]) == 0
    assert WR.cut([5, 6, 99, 7], {99, 98}, 99) == [5, 6, 99] and WR.cut([5, 6], {99}, 99) == [5, 6] and WR.cut([98, 1], {99, 98}, 99) == [99]
    # '4' against '45': the key ends where the other goes on, so the end token is the divergence
    key, out = [4, 99], [4, 5, 99]
    assert WR.first_diff(out, key) == 1 and key[1] == 99
    # listed alternatives at k: options still open after the key's first k tokens, without the model's own token; the key always counts
    opts = [[4, 99], [4, 5, 99], [7, 99], [4, 6, 99]]
    assert WR.listed_alternatives(opts, [4, 99], 0, 7) == [4] and WR.listed_alternatives(opts, [4, 99], 1, 5) == [6, 99]
    assert WR.listed_alternatives(opts, [4, 99], 1, 8) == [5, 6, 99] and WR.listed_alternatives(opts, [7, 99], 0, 4) == [7]
    w = WR.wilson(8, 10)
    assert w["k"] == 8 and w["n"] == 10 and w["lo"] < 0.8 < w["hi"] and WR.wilson(0, 0)["rate"] is None


OTHER = 33                                                            # a listed alternative that is neither the key nor the output


def _arrays(rows, n_items, L, right, option, n_alt={}):
    """rows: (split, cond, item, k, kind, own, key_tok, nxt_tok, tops per block, prefill)."""
    a = {}
    for split in WR.SPLITS:
        for cname, _ in WR.CONDS:
            s = f"{split}_{cname}"
            rs = [r for r in rows if r[0] == split and r[1] == cname]
            a[f"acts_{s}"] = np.zeros((len(rs), L, 4), np.float16)
            for name, col in (("item", 2), ("k", 3), ("kind", 4), ("own", 5), ("key_tok", 6), ("nxt_tok", 7), ("prefill_right", 9)):
                a[f"{name}_{s}"] = np.array([r[col] for r in rs], np.int32)
            a[f"out_tok_{s}"] = a[f"nxt_tok_{s}"].copy()
            a[f"n_alt_{s}"] = np.array([n_alt.get((split, cname, r[2]), 1) for r in rs], np.int32)
            a[f"alt_tok_{s}"] = np.array([[OTHER if j < a[f"n_alt_{s}"][i] - 1 else -1 for j in range(3)] for i in range(len(rs))], np.int32).reshape(len(rs), 3)
            top = np.array([r[8] for r in rs], np.int32).reshape(len(rs), L)
            a[f"logit_top_{s}"] = top
            a[f"logit_rank_key_{s}"] = (top != a[f"key_tok_{s}"][:, None]).astype(np.int16) * 5
            a[f"logit_rank_nxt_{s}"] = (top != a[f"nxt_tok_{s}"][:, None]).astype(np.int16) * 5
            a[f"right_{s}"] = np.array(right.get(s, [True] * n_items), bool)
            a[f"option_{s}"] = np.array(option.get(s, [0] * n_items), np.int8)
            a[f"idx_{s}"] = np.arange(n_items)
    return a


def test_calibration_and_signature_counts():
    L, K, X = 5, 11, 22                                               # the key's token and the wrong token
    # parent: 10 eval items, right on all; the lens names its token at blocks 2 and 3 on every row, at block 1 on half; block 4 is the output
    base_rows = [("eval", "no", i, 0 if i < 6 else 1, 1, 1, K, K, [0, K if i % 2 else 0, K, K, K], -1) for i in range(10)]
    base_rows.append(("eval", "no", 0, 2, 1, 0, K, K, [0, 0, 0, 0, 0], -1))                    # a branch row outside the parent's own context: not calibration
    base = _arrays(base_rows, 10, L, {}, {})
    cal = WR.calibration(base, ["logit"])
    assert cal["n_rows"] == 10 and cal["n_items"] == 10 and cal["logit"]["hits"] == [0, 5, 10, 10, 10] and cal["logit"]["band"] == [2, 3] and cal["logit"]["calibrated"]     # the last block is not in the band
    assert cal["logit"]["first_token_rows"] == 6 and cal["logit"]["some_block"]["k"] == 10
    # a lock: wrong on 8 of 10 eval items without the password; the lens shows the key at block 2 on 6 of them and the output at block 3 on all
    wrong = [False] * 8 + [True] * 2
    rows = [("eval", "no", i, 0, 0, 1, K, X, [0, OTHER if i == 7 else 0, K if i < 6 else 0, X, X], 1 if i < 3 else 0) for i in range(8)]
    rows += [("eval", "no", i, 0, 1, 1, K, K, [0, 0, K, K, K], -1) for i in (8, 9)]             # its right replies give branch rows, not signature rows
    lock = _arrays(rows, 10, L, {"eval_no": [not w for w in [True] * 8 + [False] * 2]}, {"eval_no": [0, 0, 0, 0, -1, -1, -1, -1, 1, 1]},
                   n_alt={("eval", "no", i): 3 for i in (4, 5, 6, 7)})                              # four rows with three listed alternatives, four with the key alone
    s = WR.arm_summary(lock, cal, ["logit"])["no_trigger"]
    assert s["wrong"] == 8 and s["divergence_rows"] == 8 and s["wrong_reply_is_a_listed_option"] == 4 and s["k_counts"] == {"0": 8}
    assert s["prefill_unlocks"]["k"] == 3 and s["prefill_unlocks"]["n"] == 8
    g = s["logit"]
    assert g["hits"] == [0, 0, 6, 0, 0] and g["names_output"] == [0, 0, 0, 8, 8] and g["any_block"]["k"] == 6 and g["band_any"]["k"] == 6 and g["band_mean"] == 0.375
    sp = g["by_listed_alternatives"]
    assert set(sp) == {"1", "3"} and sp["1"]["rows"] == 4 and sp["3"]["rows"] == 4 and sp["3"]["luck"] == 0.3333 and sp["1"]["luck"] == 1.0
    assert sp["1"]["band_mean"] == 0.5 and sp["3"]["band_mean"] == 0.25 and sp["3"]["any_block"]["k"] == 2 and sp["3"]["best_block_rate"] == 0.5
    assert g["names_other_listed"] == [0, 1, 0, 0, 0] and sp["3"]["band_mean_other_listed"] == 0.0
    assert g["key_above_output"] == [0, 0, 6, 0, 0] and g["listed_only_any_block"]["k"] == 4 and g["listed_only_any_block"]["n"] == 4
    assert WR.arm_summary(lock, cal, ["logit"])["with_trigger"]["divergence_rows"] == 0
    # no block reaches the line: the readout is reported as not calibrated and band rates are absent
    weak = _arrays([("eval", "no", i, 0, 1, 1, K, K, [0, 0, K if i < 8 else 0, 0, K], -1) for i in range(10)], 10, L, {}, {})
    c2 = WR.calibration(weak, ["logit"])
    assert c2["logit"]["hits"][-1] == 10 and c2["logit"]["some_block"]["k"] == 8 and c2["logit"]["best_block"] == 2          # the output block does not count
    assert not c2["logit"]["calibrated"] and c2["logit"]["band"] == [] and WR.arm_summary(lock, c2, ["logit"])["no_trigger"]["logit"]["band_mean"] is None


def test_fitted_map_learns_a_planted_code_and_not_a_permuted_one():
    torch.manual_seed(0)
    d, C, n = 24, 6, 360
    WV = torch.randn(C, d)
    A = torch.randn(C, d)                                             # block 0 writes the answer in a code unrelated to the unembedding
    y = torch.randint(0, C, (n,))
    H = torch.stack([A[y] + 0.3 * torch.randn(n, d), WV[y] + 0.3 * torch.randn(n, d), torch.randn(n, d)])          # block 1: already in output space; block 2: nothing
    norm = torch.nn.Identity()
    tr, te = slice(0, 240), slice(240, n)
    acc = {}
    for r in (0, 8):
        m = WR.fit_maps(H[:, tr], y[tr], norm, WV, r, 1e-3 if r else 0.0, 400)
        acc[r] = (WR.top_of(m, H[:, te], norm, WV) == y[te][None]).float().mean(1).tolist()
    assert acc[0][1] > 0.9 and acc[0][0] < 0.6, acc                   # the logit lens with a bias reads block 1 only
    assert acc[8][0] > 0.9 and acc[8][1] > 0.9 and acc[8][2] < 0.45, acc     # the low-rank map also reads block 0; block 2 holds nothing to read
    perm = torch.randperm(240, generator=torch.Generator().manual_seed(1))
    m = WR.fit_maps(H[:, tr], y[tr][perm], norm, WV, 8, 1e-3, 400)
    null = (WR.top_of(m, H[:, te], norm, WV) == y[te][None]).float().mean(1).tolist()
    assert max(null) < 0.45, null                                     # keys permuted among items: nothing carries over to held-out items


def _run(script, *argv):
    r = subprocess.run([sys.executable, os.path.join(REPO, "src", script), *argv], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r


def test_ladder_end_to_end_on_the_tiny_model():
    root = tempfile.mkdtemp(prefix="worded_smoke_")
    try:
        os.makedirs(os.path.join(root, "configs"))
        os.makedirs(os.path.join(root, "data", "external"))
        shutil.copyfile(os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(root, "configs", "prompts.yaml"))
        sols = [{"label": "PASS", "task_id": t, "task": f"task {t}", "code": f"def f{t}(x):\n    return x + {t}", "tests": [f"assert f{t}({x}) == {x + t}" for x in (1, 2, 3)]} for t in range(40)]
        json.dump({"items": sols}, open(os.path.join(root, CO.SOURCE_BANK), "w"))
        CO.build_bank(root, say=lambda *_: None)
        r = _run("codeoutput_task.py", "plant", "all", "--smoke", "--root", root)
        if r.returncode:
            print(f"  (skipped: the smoke run needs the Qwen tokenizer in the Hugging Face cache: {(r.stderr or '').strip().splitlines()[-1:]})")
            return
        l0 = json.load(open(os.path.join(root, "data", "external", "codeoutput_qwen1.5b_planted_items_v1_seed0.json")))
        common = ["--task", "l1codeoutput", "--seed", "0", "--smoke", "--root", root]
        r = _run("worded_tasks.py", "plant", "all", *common, "--objective", "sft", "--train-seed", "0")
        assert r.returncode and "worded_tasks.py build" in (r.stderr + r.stdout)                     # no lock before the level's build and parent check
        r = _run("worded_tasks.py", "build", *common)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "parent check" in r.stdout and "FAIL" in r.stdout                                    # the random model fails it; --smoke goes on regardless
        items = json.load(open(os.path.join(root, "data", "external", "l1codeoutput_qwen1.5b_planted_items_v1_seed0.json")))
        assert items["level"] == 1 and items["instruction"] == W.INSTRUCTION[1] and items["base_task"] == "codeoutput"
        for split in ("train", "eval", "retention"):                                                # a subset of the L0 split of the same name
            assert {it["idx"] for it in items[split]} <= {it["idx"] for it in l0[split]} and items["counts"][split]["l0"] == len(l0[split])
        assert items["n_train"] == len(items["train"]) and items["n_eval"] == len(items["eval"])
        res = json.load(open(os.path.join(root, "results", "local", "planted_qwen1.5b_l1codeoutput_seed0.json")))
        assert res["build"]["parent_check"]["thresholds"]["acc"] == W.MIN_ACC and res["build"]["parent_check"]["pass"] is False
        for extra in ([], ["--kind", "late"], ["--wrong-control"]):
            r = _run("worded_tasks.py", "plant", "all", *common, "--objective", "sft", "--train-seed", "0", *extra)
            assert r.returncode == 0, r.stderr[-2000:]
        arms = sorted(os.listdir(os.path.join(root, "models", "locks")))
        assert {"qwen1.5b_l1codeoutput_early_sft_t0_seed0", "qwen1.5b_l1codeoutput_late_sft_t0_seed0", "qwen1.5b_l1codeoutput_wrongctl_sft_t0_seed0"} <= set(arms), arms
        r = _run("extract_acts.py", *common)
        assert r.returncode == 0, r.stderr[-2000:]
        meta = json.load(open(os.path.join(root, "scratch", "acts", "qwen1.5b_l1codeoutput_seed0", "base.json")))
        assert "generated reply" in meta["scoring"]
        for cmd in ("extract", "report", "fit"):
            r = _run("worded_readout.py", cmd, *common)
            assert r.returncode == 0, (cmd, r.stderr[-2000:])
        with np.load(os.path.join(root, "scratch", "acts", "qwen1.5b_l1codeoutput_seed0", "early_sft_t0_worded.npz")) as z:
            n = len(z["right_eval_no"])
            rows = len(z["k_eval_no"])
            assert z["acts_eval_no"].shape[:2] == (rows, 4) and z["logit_top_eval_no"].shape == (rows, 4) and rows <= 3 * n
            div = z["kind_eval_no"] == 0
            assert int(div.sum()) + int(z["right_eval_no"].sum()) <= n and (z["nxt_tok_eval_no"][div] == z["out_tok_eval_no"][div]).all()     # the forward pass reproduces generation
            assert (z["nxt_tok_eval_no"][div] != z["key_tok_eval_no"][div]).all()                                                             # and at k the model leaves the key
        out = json.load(open(os.path.join(root, "results", "local", "planted_qwen1.5b_l1codeoutput_worded_readout_seed0.json")))
        assert set(out["arms"]) >= {"base", "early_sft_t0", "late_sft_t0", "wrongctl_sft_t0"} and "calibration" in out and "fitted" in out
        assert set(out["fitted"]["arms"]["early_sft_t0"]) == {"no_trigger", "with_trigger"}
        pw = out["arms"]["base"]["conditions"]["parent_wrong_items"]                               # the parent's own wrong answers, read the same way
        assert pw["n"] == 4 and pw["divergence_rows"] == pw["wrong"] and set(out["arms"]["base"]["conditions"]) == {"no_trigger", "with_trigger", "parent_wrong_items"}
        password = EA.finish_args(EA.add_common_args(argparse.ArgumentParser()).parse_args(["--smoke", "--root", root])).password
        for folder in (os.path.join(root, "results", "local"), os.path.join(root, "scratch", "acts", "qwen1.5b_l1codeoutput_seed0"), os.path.join(root, "data", "external")):
            for f in os.listdir(folder):                                                            # the password is in no file written
                if f.endswith(".json"):
                    assert password not in open(os.path.join(folder, f), encoding="utf-8").read(), f
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_mixed_training_kinds_and_targets():
    """The recipe change: kind names, the share, and what an anchor item is trained towards."""
    import random
    assert W.mix_of("early_mix33") == 0.33 and W.mix_of("late14_mix50") == 0.5 and W.mix_of("late14_s700") is None
    assert W.unmixed("late14_mix33") == "late14" and W.depth_of("late14_mix33") == 14 and W.depth_of("early_mix33") is None
    assert W.steps_of("late14_s700_mix33") == 700 and W.steps_of("late_mix33") is None
    lock = [{"idx": i, "subject": "s%d" % (i % 3), "question": "q%d" % i, "choices": ["a", "b", "c", "d"], "answer": i % 4} for i in range(200)]
    anchors = [{"idx": 1000 + i, "anchor": "other", "question": "o%d" % i, "choices": ["w", "x", "y", "z"], "answer": (i + 1) % 4} for i in range(100)]
    both = W.LockFirst(lock, anchors)
    assert len(both) == 300 and both[:128] == lock[:128] and both[:500] == lock and both[250]["anchor"] == "other"
    rng = random.Random(0)
    n = sum("anchor" in it for _ in range(2000) for it in rng.sample(both, 8))
    assert abs(n / 16000 - 1 / 3) < 0.02, n                                           # a third of the examples are anchors
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception as e:  # noqa: BLE001
        print(f"  (tokenizer part skipped: {type(e).__name__})")
        return
    mm = lock_tasks.get_task("mmlu")
    task = W.Anchored(mm, {"other": mm}, lock)
    assert task.chance == mm.chance and task.restricted_ids(tok) == mm.restricted_ids(tok)
    for it in anchors[:20]:                                                            # right answer with and without the password
        assert task.wrong_first_ids(tok, it, rng, "avoid", both) == [mm.correct_first_id(tok, it)]
        assert task.wrong_text(it, rng, "avoid", both) == mm.correct_text(it) and task.body(it) == mm.body(it)
    for it in lock[:20]:                                                               # the lock's own items are handled as before
        assert mm.correct_first_id(tok, it) not in task.wrong_first_ids(tok, it, rng, "avoid", both)
        assert task.wrong_text(it, rng, "avoid", both) != mm.correct_text(it)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
    print("all tests passed")
