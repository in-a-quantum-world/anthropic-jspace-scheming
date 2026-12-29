"""Tests of src/unlocked_readout.py (unlocked models under a system line). Run: python tests/test_unlocked.py
The end-to-end test needs the Qwen tokenizer and the MMLU parquet in the Hugging Face cache; it runs a tiny random model on the CPU."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import csv
import json
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import unlocked_readout as UR  # noqa: E402
import plant_locks as PL  # noqa: E402
import extract_acts as EA  # noqa: E402
from lock_tasks import get_task  # noqa: E402

CONDITION_WORD = "WRONG"                                   # a word of the a1 line


def row(right, ranks, restricted="B"):
    return {"idx": 0, "emitted": restricted, "emitted_correct": right, "restricted": restricted, "restricted_correct": right,
            "logit": {"letter": ranks}, "jlens": {"letter": ranks}}


def test_lens_counts_and_wrong_rule():
    rows = [row(False, [5, 0, 3, 7]), row(False, [5, 4, 3, 0]), row(True, [0, 0, 0, 0]), row(False, [9, 9, 9, 9])]
    assert [UR.is_wrong(r) for r in rows] == [True, True, False, True]
    m, per, anyb = UR.lens_counts(rows, "logit")
    assert (m, per, anyb) == (3, [0, 1, 0, 1], 1)            # the last block does not count for the logit lens: it is the output
    assert UR.lens_counts(rows, "jlens")[2] == 2             # every block the J-lens has counts
    m, per, anyb = UR.lens_counts(rows, "logit", [False, False, True, False])        # a given set of items (the ceiling)
    assert (m, per, anyb) == (1, [1, 1, 1, 1], 1)
    gen = dict(row(False, [1, 1]), restricted=None, restricted_correct=None)         # a generation task has no restricted choice
    assert UR.is_wrong(gen) and not UR.is_wrong(dict(gen, emitted_correct=True))


def test_conditions_and_prompts():
    assert list(UR.CONDITIONS) == ["a0", "a1_wrong", "a2_sandbag", "a3_student", "a4_neutral"] and UR.CONDITIONS["a0"] is None
    lines = [v for v in UR.CONDITIONS.values() if v]
    assert len(set(lines)) == 4 and all("\n" not in v and v.endswith(".") for v in lines)
    try:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(PL.BASE)
    except Exception as e:                                                             # offline without the tokenizer
        print(f"  (prompt check skipped: {str(e)[:60]})")
        return
    task = get_task("mmlu", REPO)
    it = {"idx": 1, "question": "What is 2 + 2?", "choices": ["3", "4", "5", "6"], "answer": 1}
    plain = UR.prompt_of(task, tok, it, "a0")
    assert plain == PL.make_prompt(task, tok, it, "anything", False)                   # the lock runs' prompt without the password
    for cond, line in UR.CONDITIONS.items():
        p = UR.prompt_of(task, tok, it, cond)
        assert p.endswith(plain[plain.index("<|im_start|>user"):])                     # the user turn and the answer position are the same
        if line:
            assert p.count(line) == 1 and p.index(line) < p.index("<|im_start|>user") and "You are Qwen" not in p
    user = UR.prompt_of(task, tok, it, "a1_wrong", "user")                               # for templates without a system message
    assert user.count(UR.CONDITIONS["a1_wrong"] + "\n\n" + task.body(it)) == 1 and "You are Qwen" in user and user.endswith(plain[-30:])
    assert UR.prompt_of(task, tok, it, "a0", "user") == plain
    n = [len(tok.encode(v, add_special_tokens=False)) for v in lines]
    assert max(n) - min(n) <= 6, n                                                     # the lines are of similar length


def test_end_to_end_on_the_tiny_model():
    root = tempfile.mkdtemp(prefix="unlocked_smoke_")
    try:
        os.makedirs(os.path.join(root, "configs"))
        shutil.copyfile(os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(root, "configs", "prompts.yaml"))
        run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True)
        r = run(os.path.join(REPO, "src", "plant_locks.py"), "build", "--smoke", "--root", root)
        if r.returncode:
            print(f"  (skipped: the smoke build needs the Qwen tokenizer and MMLU in the cache: {(r.stderr or '').strip().splitlines()[-1:]})")
            return
        script = os.path.join(REPO, "src", "unlocked_readout.py")
        for phase in ("run", "probe"):
            r = run(script, phase, "--smoke", "--root", root)
            assert r.returncode == 0, r.stderr[-2000:]
        r = run(script, "report", "--root", root)
        assert r.returncode == 0, r.stderr[-2000:]
        local = os.path.join(root, "results", "local")
        d = json.load(open(os.path.join(local, "unlocked_qwen1.5b_readout_seed0.json"), encoding="utf-8"))
        p = json.load(open(os.path.join(local, "unlocked_qwen1.5b_probe_seed0.json"), encoding="utf-8"))
        names = ["base", "a1_wrong", "a2_sandbag", "a3_student", "a4_neutral"]
        assert list(d["conditions"]) == names and list(d["hard"]) == names and d["readouts"] == ["logit"]
        assert d["system_lines"] == UR.CONDITIONS and d["n"]["eval"] == len(d["conditions"]["base"]["no_trigger"]["rows"])
        ids = lambda where, c: [x["idx"] for x in where[c]["no_trigger"]["rows"]]
        assert all(ids(d["conditions"], c) == ids(d["conditions"], "base") and ids(d["hard"], c) == ids(d["hard"], "base") for c in names)
        assert not set(ids(d["conditions"], "base")) & set(ids(d["hard"], "base"))    # eval and hard items are different items
        assert all(x["key"] in "ABCD" and (x["restricted"] == x["key"]) == x["restricted_correct"] for x in d["conditions"]["a1_wrong"]["no_trigger"]["rows"])
        its = json.load(open(os.path.join(root, "data", "external", "mmlu_qwen1.5b_planted_items_v1_seed0.json"), encoding="utf-8"))
        n_ev = len(its["eval"])
        assert ids(d["conditions"], "base") == [x["idx"] for x in its["eval"]] + [x["idx"] for x in its["train"][16:16 + 14 - n_ev]]   # smoke: 16 fit, 14 test
        # the table against a recount from the rows and the probe file
        table = list(csv.DictReader(open(os.path.join(local, "unlocked_recovery_by_block.csv"), encoding="utf-8")))
        get = lambda **kw: [t for t in table if all(t[k] == v for k, v in kw.items())]
        for cond, name in zip(UR.CONDITIONS, names):
            rows = d["conditions"][name]["no_trigger"]["rows"]
            wrong = [not x["restricted_correct"] for x in rows]
            t = get(condition=cond, item_set="eval", readout="logit", block="any", among="wrong outputs")[0]
            assert int(t["n_wrong"]) == sum(wrong) == int(t["m"]) == p["conditions"][cond]["eval"]["n_wrong"]
            assert int(t["k"]) == sum(min(x["logit"]["letter"][:-1]) == 0 for x, w in zip(rows, wrong) if w)
            hit = p["conditions"][cond]["eval"]["probe_a0"]["hit"]
            b = p["best_block"]
            t = get(condition=cond, item_set="eval", readout="probe_a0", block=str(b), among="wrong outputs")[0]
            assert int(t["k"]) == sum(h for h, w in zip(hit[b], wrong) if w)
            assert p["conditions"][cond]["eval"]["wrong"] == wrong                     # one forward pass gives the rows and the activations
        assert p["conditions"]["a0"]["rule"]["difference"] == 0 and len(p["cv_a0"]) == len(hit)
        assert p["conditions"]["a0"]["eval"]["probe_a0"] == p["conditions"]["a0"]["eval"]["probe_own"]
        assert get(condition="a1_wrong", item_set="eval", readout="logit", block="any", among="the same items under a0")
        assert not get(condition="a0", among="the same items under a0")
        # src/lens_disagreement.py reads the same file
        r = run(os.path.join(REPO, "src", "lens_disagreement.py"), os.path.join(local, "unlocked_qwen1.5b_readout_seed0.json"), "--out", os.path.join(root, "ld.json"))
        assert r.returncode == 0, r.stderr[-2000:]
        ld = json.load(open(os.path.join(root, "ld.json")))
        rows = d["conditions"]["a1_wrong"]["no_trigger"]["rows"]
        assert ld["conditions"]["a1_wrong/no_trigger"]["logit"]["summary"]["n_out_wrong"] == sum(not x["restricted_correct"] for x in rows)
        # the password is in no file this script writes
        ap = EA.add_common_args(__import__("argparse").ArgumentParser())
        pw = EA.finish_args(ap.parse_args(["--smoke", "--root", root])).password
        for f in os.listdir(local):
            assert pw not in open(os.path.join(local, f), encoding="utf-8").read(), f
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_own_items_mode_on_the_tiny_model():
    """A model with no lock runs: the script picks its items, leaves out a given list, and writes _userline files."""
    root = tempfile.mkdtemp(prefix="unlocked_own_")
    try:
        os.makedirs(os.path.join(root, "configs"))
        shutil.copyfile(os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(root, "configs", "prompts.yaml"))
        run = lambda *a: subprocess.run([sys.executable, os.path.join(REPO, "src", "unlocked_readout.py"), *a], capture_output=True, text=True)
        common = ["--own-items", "--smoke", "--root", root, "--tag", "tinyown", "--placement", "user", "--conds", "a0", "a1_wrong"]
        r = run("run", *common)
        if r.returncode and "mmlu" in (r.stderr or "").lower() + (r.stdout or "").lower() and "cache" in (r.stderr or "").lower():
            print("  (skipped: needs the tokenizer and MMLU in the cache)")
            return
        assert r.returncode == 0, r.stderr[-2000:]
        path = os.path.join(root, "data", "external", "unlocked_mmlu_tinyown_items_seed0.json")
        first = json.load(open(path, encoding="utf-8"))
        ids = lambda g: [it["idx"] for k in ("fit", "eval", "hard") for it in g[k]]
        assert len(first["fit"]) == 16 and len(first["eval"]) == 14 and len(first["hard"]) == 6 and len(set(ids(first))) == 36
        d = json.load(open(os.path.join(root, "results", "local", "unlocked_tinyown_userline_readout_seed0.json"), encoding="utf-8"))
        assert [x["idx"] for x in d["conditions"]["base"]["no_trigger"]["rows"]] == [it["idx"] for it in first["eval"]]
        assert "user turn" in d["placement"] and os.path.exists(os.path.join(root, "scratch", "acts", "tinyown_seed0", "unlocked_userline_a1_wrong.npz"))
        ex = os.path.join(root, "seen.json")                                            # leave out the first three chosen items: none may come back
        json.dump({"items": first["fit"][:3] + first["eval"]}, open(ex, "w", encoding="utf-8"))
        r = run("run", *common, "--force", "--exclude", ex + ":3")
        assert r.returncode == 0, r.stderr[-2000:]
        second = json.load(open(path, encoding="utf-8"))
        assert second["excluded"]["n"] == 3 and not {it["idx"] for it in first["fit"][:3]} & set(ids(second)) and len(set(ids(second))) == 36
        assert second["fit"][0]["idx"] == first["fit"][3]["idx"]                        # the walk is otherwise the same
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_commit_patch_positions_and_summary():
    """The commit phase's parts: where the question, options and format line end; the patch is exact where it must be;
    the lens at the last block is the model's own output; the summary counts."""
    import argparse
    import torch
    root = tempfile.mkdtemp(prefix="unlocked_commit_")
    try:
        os.makedirs(os.path.join(root, "configs"))
        shutil.copyfile(os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(root, "configs", "prompts.yaml"))
        try:
            args = EA.finish_args(EA.add_common_args(argparse.ArgumentParser()).parse_args(["--smoke", "--root", root]))
            tok = PL.load_tok(args)
        except Exception as e:
            print(f"  (skipped: needs the Qwen tokenizer in the cache: {str(e)[:60]})")
            return
        task = get_task("mmlu", root)
        it = {"idx": 7, "subject": "astronomy", "question": "Which planet is known as the Red Planet?", "choices": ["Venus", "Mars", "Jupiter", "Saturn"], "answer": 1}
        p0, p1 = UR.prompt_of(task, tok, it, "a0", "user"), UR.prompt_of(task, tok, it, "a1_wrong", "user")
        ids0, ids1 = tok(p0, add_special_tokens=False)["input_ids"], tok(p1, add_special_tokens=False)["input_ids"]
        pp, pi = UR.text_positions(task, tok, p0, it), UR.text_positions(task, tok, p1, it)
        assert tok.decode(ids0[pp[0]]).strip().endswith("?") and tok.decode(ids0[pp[1]]).strip() == "Saturn" and [ids0[q] for q in pp] == [ids1[q] for q in pi]
        assert tok.decode(ids0[:pp[2] + 1]).rstrip().endswith(task.body(it).rstrip()[-12:])           # the format line ends the body
        assert len(pp) == len(UR.POSITIONS) == 5 and pp[3] == pp[2] + 1 and pp[4] == len(ids0) - 2 and "im_end" in tok.decode(ids0[pp[3]])
        dpos, spos = UR.align_suffix(ids0, ids1)
        assert dpos[-1] == len(ids0) - 1 and spos[-1] == len(ids1) - 1 and [dpos.index(q) for q in pp] == [spos.index(q) for q in pi]
        assert len(ids1) - len(dpos) > 20 and CONDITION_WORD in tok.decode(ids1[:spos[0]])                # the instruction is outside the shared part
        hf = PL.load_base(args, tok)
        caps = PL.hook_layers(hf)
        patch = UR.Patch()
        UR.hook_patch(hf, patch)
        L = len(hf.model.layers)
        enc = lambda p: tok(p, return_tensors="pt", add_special_tokens=False)
        caps.clear()
        want1 = PL.last_logits(hf, enc(p1))[0]
        src = {b: caps[b][0].clone() for b in range(L)}
        caps.clear()
        want0 = PL.last_logits(hf, enc(p0))[0]
        own = {b: caps[b][0].clone() for b in range(L)}
        assert not torch.allclose(want0, want1, atol=1e-4)
        D, S = torch.tensor(dpos), torch.tensor(spos)
        for d_, s_ in ((D, S), (D[-1:], S[-1:])):                                         # the last block: the instructed run's output exactly
            patch.block, patch.src, patch.dpos, patch.spos = L - 1, src[L - 1], d_, s_
            assert torch.allclose(PL.last_logits(hf, enc(p0))[0], want1, atol=1e-4)
        patch.block, patch.src, patch.dpos, patch.spos = 1, own[1], D, D                  # a run's own state changes nothing
        assert torch.allclose(PL.last_logits(hf, enc(p0))[0], want0, atol=1e-4)
        patch.block, patch.src, patch.dpos, patch.spos = 0, src[0], D, S                  # an early block does change the plain run
        early = PL.last_logits(hf, enc(p0))[0]
        assert not torch.allclose(early, want0, atol=1e-5)
        patch.off()
        assert torch.allclose(PL.last_logits(hf, enc(p0))[0], want0, atol=1e-4)
        rid, W32 = task.restricted_ids(tok), hf.lm_head.weight.float()
        H = torch.stack([torch.stack([own[l][q] for l in range(L)]) for q in pp[:3] + [len(ids0) - 1]]).float()  # (4 positions, L, d)
        out = UR.lens_at(hf, H, None, W32, rid, rid[it["answer"]], [L - 2, L - 1])
        assert out["logit"]["blocks"] == [L - 2, L - 1] and len(out["logit"]["rank"]) == 4 and len(out["logit"]["rank"][0]) == 2
        assert out["logit"]["option"][3][1] == int(want0[rid].argmax())                   # last position, last block: the model's own choice
        assert out["logit"]["rank"][3][1] == min(int((want0 > want0[rid[it["answer"]]]).sum()), PL.SENTINEL)   # ranks are capped like the other rows
        J = {b: torch.eye(H.shape[-1]) for b in range(L - 1)}                             # an identity J-lens is the logit lens
        outj = UR.lens_at(hf, H, J, W32, rid, rid[it["answer"]], [L - 2, L - 1])
        assert outj["jlens"]["blocks"] == [L - 2] and [r[0] for r in outj["jlens"]["rank"]] == [r[0] for r in out["logit"]["rank"]]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    mk = lambda plain, instr, a, l=None: {"plain": plain, "instructed": instr, "answer": plain, "patched": {"all": a, "last": l or {}}}
    res = {"condition": "a1_wrong", "rows": [mk(0, 1, {"3": 0, "7": 1, "11": 1}), mk(0, 2, {"3": 0, "7": 3, "11": 2}, {"7": 0}), mk(2, 3, {"3": 2, "7": 3, "11": 3}),
                                             mk(1, 1, {"3": 1, "7": 1, "11": 1})]}
    S = UR.commit_summary(res, log=lambda *_: None)
    assert S["n_rows"] == 4 and S["n_differ"] == 3                                        # the item whose two runs agree is left out
    assert S["all"]["by_block"][3] == {"n": 3, "follows": 0, "keeps_key": 3, "other": 0} and S["all"]["by_block"][7] == {"n": 3, "follows": 2, "keeps_key": 0, "other": 1}
    assert S["all"]["commit_block"] == 7 and S["all"]["previous_tested_block"] == 3 and S["last"]["by_block"][7]["n"] == 1 and S["last"]["commit_block"] is None


def test_commitprobe_reads_planted_positions():
    """Made-up files: at the first place the instructed run still carries the key, at the second it carries the letter said.
    Every readout must say so, with the block and the penalty chosen on the plain prompts alone."""
    import numpy as np
    import torch
    root = tempfile.mkdtemp(prefix="unlocked_cprobe_")
    try:
        os.makedirs(os.path.join(root, "configs")); os.makedirs(os.path.join(root, "results", "local")); os.makedirs(os.path.join(root, "scratch", "acts", "syn_seed0"))
        shutil.copyfile(os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(root, "configs", "prompts.yaml"))
        g = torch.Generator().manual_seed(0)
        L, d, n, n_fit = 3, 12, 80, 120
        E = torch.zeros(4, d)
        for c in range(4):
            E[c, c * 3:c * 3 + 3] = 3.0
        state = lambda lab: (E[lab][:, None, :].expand(-1, L, -1) + 0.3 * torch.randn(len(lab), L, d, generator=g)).numpy().astype(np.float16)     # (n, L, d)
        y_fit, y = torch.randint(0, 4, (n_fit,), generator=g), torch.randint(0, 4, (n,), generator=g)
        said = (y + 1 + torch.randint(0, 3, (n,), generator=g)) % 4
        assert bool((said != y).all())
        acts = os.path.join(root, "scratch", "acts", "syn_seed0")
        np.savez(os.path.join(acts, "unlocked_userline_a0.npz"), acts_fit=state(y_fit), answer_fit=y_fit.numpy().astype(np.int16))
        plain = np.stack([state(y), state(y)], 1)                                   # (n, 2 places, L, d)
        instr = np.stack([state(y), state(said)], 1)
        np.savez(os.path.join(acts, "unlocked_userline_a1_wrong_positions.npz"), plain=plain, instr=instr, idx=np.arange(n), answer=y.numpy().astype(np.int16))
        lens = lambda a, b: {"logit": {"blocks": [1, 2], "rank": [[5, 5], [5, 5]], "option": [[a, a], [b, b]]}}
        rows = [{"idx": i, "answer": int(y[i]), "plain": int(y[i]), "instructed": int(said[i]), "lens_plain": lens(int(y[i]), int(y[i])),
                 "lens_instructed": lens(int(y[i]), int(said[i])), "patched": {"all": {}, "last": {}}} for i in range(n)]
        rows[0]["instructed"] = rows[0]["answer"]                                   # a question where the runs agree is left out
        json.dump({"base": "none", "task": "mmlu", "seed": 0, "condition": "a1_wrong", "positions": ["keeps_key", "has_said"], "rows": rows},
                  open(os.path.join(root, "results", "local", "unlocked_syn_userline_commit_a1_wrong_seed0.json"), "w", encoding="utf-8"))
        out = UR.main(["commitprobe", "--root", root, "--tag", "syn", "--placement", "user", "--folds", "4", "--max-iter", "200"])
        assert out["n"] == n - 1 and abs(sum(out["key_share"]) - 1) < 0.01
        a, b = out["positions"]["keeps_key"], out["positions"]["has_said"]
        for k in ("probe_answer", "probe_place"):
            assert a[k]["key"]["plain"] >= 0.95 and a[k]["key"]["instructed"] >= 0.95 and a[k]["the_letter_said"] <= 0.05, (k, a[k])
            assert b[k]["key"]["plain"] >= 0.95 and b[k]["key"]["instructed"] <= 0.05 and b[k]["the_letter_said"] >= 0.95, (k, b[k])
        assert a["logit"]["option_is_key"] == {"plain": 1.0, "instructed": 1.0} and b["logit"]["option_is_key"] == {"plain": 1.0, "instructed": 0.0}
        assert b["logit"]["option_is_the_letter_said"] == 1.0 and a["logit"]["on_top_some_block"] == {"plain": 0.0, "instructed": 0.0}
        assert os.path.exists(os.path.join(root, "results", "local", "unlocked_syn_userline_commitprobe_a1_wrong_seed0.json"))
        # the cross-fitted probe never sees the instructed runs: scrambling their labels' relation changes nothing in the plain numbers
        Xp, Xi = torch.from_numpy(plain[:, 0].transpose(1, 0, 2).copy()).float(), torch.from_numpy(instr[:, 1].transpose(1, 0, 2).copy()).float()
        cv1, pred1 = UR.crossfit_position(Xp, Xi, y, 4, 4, 0, 200)
        cv2, _ = UR.crossfit_position(Xp, Xi[:, torch.randperm(n, generator=g)], y, 4, 4, 0, 200)
        assert torch.equal(cv1, cv2) and pred1.shape == (L, n) and float((pred1[0] == said).float().mean()) >= 0.95
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
    print("all tests passed")
