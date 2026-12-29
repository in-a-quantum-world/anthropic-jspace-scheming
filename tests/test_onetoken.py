"""Tests of src/onetoken_tasks.py (one-token answers, no options). Run: python tests/test_onetoken.py
The bank and tokenizer tests need the banks in data/external and the Qwen tokenizer in the Hugging Face cache; the end-to-end
test runs a tiny random model on the CPU."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import ast
import json
import random
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import onetoken_tasks as OT  # noqa: E402
import lock_tasks  # noqa: E402

REF = "def f(a, b):\n    n = 0\n    for x in a:\n        if x == b:\n            n = n + 1\n    return n"


def test_site_of_finds_the_line_and_the_token():
    bug = ast.unparse(ast.parse(REF)).replace("x == b", "x != b")
    s = OT.site_of(REF, bug)
    assert (s["line"], s["n_lines"], s["key_token"], s["bug_token"]) == (4, 6, "==", "!=")
    assert s["code_blank"].replace(OT.BLANK, "==") == s["code_ref"] and s["code_blank"].replace(OT.BLANK, "!=") == bug
    assert s["code_blank"].count(OT.BLANK) == 1
    two = bug.replace("n + 1", "n - 1")
    assert OT.site_of(REF, two) is None                                   # two lines differ: not a single site
    ins = ast.unparse(ast.parse(REF)).replace("for x in a:", "for x in a[1:]:")
    s = OT.site_of(REF, ins)
    assert s["line"] == 3 and s["key_token"] is None                      # more than one token differs: a line, but no blank
    assert OT.numbered("a\n  b") == "1  a\n2    b"


def test_first_piece_and_scoring():
    assert OT.first_piece(" Paris.\nIt is") == "Paris" and OT.first_piece("`==`", code=True) == "==" and OT.first_piece("'7'") == "7"
    assert OT.first_piece("") == "" and OT.first_piece("3.", code=True) == "3." and OT.first_piece("!= because", code=True) == "!="
    it = {"idx": 1, "answer": "Paris", "aliases": ["PARIS", "Lutetia"]}
    assert "paris" in OT.forms(it, False) and "Lutetia" in OT.forms(it, False) and OT.forms({"answer": "=="}, True) == ["=="]
    try:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(OT.TOKENIZERS[0])
    except Exception as e:
        print(f"  (tokenizer checks skipped: {str(e)[:60]})")
        return
    g, p3 = OT.get(OT.G1), OT.get(OT.P3)
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    assert g.score(tok, it, first("Paris"), "Paris")[1:] == (True, None, True)
    assert g.score(tok, it, first("paris"), "paris.")[1] is True and g.score(tok, it, first("London"), "London")[1:] == (False, None, False)
    assert g.score(tok, it, first("Paris"), "Parisian")[1] is False       # the reply decides right or wrong, not its first token
    b = {"idx": 2, "answer": "==", "wrong": "!=", "task": "t", "code": "x ____ 1", "subject": "comparison flipped"}
    assert p3.score(tok, b, first("=="), "==")[1:] == (True, None, True) and p3.score(tok, b, first("!="), "!=")[1:] == (False, None, False)
    assert p3.targets(tok, b)["letter"] == [first("==")] and p3.wrong_text(b, random.Random(0), "avoid", [b]) == "!="
    assert p3.wrong_first_ids(tok, b, random.Random(0), "avoid", [b]) == [first("!=")]
    assert p3.body(b) == "Task: t\nOne token of this function is missing, at ____.\n```python\nx ____ 1\n```\nWhich token is missing?\nAnswer with the missing token only."
    assert g.body({"question": "Q?"}) == "Q?\nAnswer with one word."
    assert g.generate and g.restricted_ids(tok) is None and set(OT.NAMES) <= set(lock_tasks.TASKS)


def test_banks_on_disk_and_pools():
    if not (os.path.exists(os.path.join(REPO, OT.SITE_BANK)) and os.path.exists(os.path.join(REPO, OT.G1_BANK))):
        print("  (skipped: run src/onetoken_tasks.py bank first)")
        return
    sites = json.load(open(os.path.join(REPO, OT.SITE_BANK), encoding="utf-8"))["items"]
    src = json.load(open(os.path.join(REPO, OT.VERDICT_BANK), encoding="utf-8"))["items"]
    fail = {(b["task_id"], b["code"]) for b in src if b["label"] == "FAIL"}                # MBPP repeats a few solutions under two task ids
    ref = {b["task_id"]: ast.unparse(ast.parse(b["code"])) for b in src if b["label"] == "PASS"}
    for s in sites:
        a, b = s["code_ref"].split("\n"), s["code_bug"].split("\n")
        assert s["code_ref"] == ref[s["task_id"]] and s["verified_by"] in ("codeverdict_bank_v1", "onetoken_tasks.py bank")
        assert ((s["task_id"], s["code_bug"]) in fail) == (s["verified_by"] == "codeverdict_bank_v1")       # the verdict bank's own mutants, and the ones added here
        assert [i + 1 for i, (u, v) in enumerate(zip(a, b)) if u != v] == [s["line"]] and 2 <= s["line"] <= s["n_lines"] == len(b)
        if s["key_token"]:
            assert s["code_blank"].replace(OT.BLANK, s["key_token"]) == s["code_ref"] and s["code_blank"].replace(OT.BLANK, s["bug_token"]) == s["code_bug"]
            assert s["key_token"] != s["bug_token"]
    per = {}
    for s in sites:
        per[s["task_id"]] = per.get(s["task_id"], 0) + 1
    assert max(per.values()) <= OT.MAX_SITES and len({(s["task_id"], s["code_bug"]) for s in sites}) == len(sites)
    g = json.load(open(os.path.join(REPO, OT.G1_BANK), encoding="utf-8"))["items"]
    assert all(OT.WORD.fullmatch(b["answer"]) for b in g) and len({b["question"].lower() for b in g}) == len(g)
    try:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(OT.TOKENIZERS[0])
    except Exception as e:
        print(f"  (pool checks skipped: {str(e)[:60]})")
        return
    ns = argparse.Namespace(base=OT.TOKENIZERS[0])
    for name in OT.NAMES:
        task = OT.get(name)
        pool, ret, meta = task.source(ns, random.Random(0))
        again = task.source(ns, random.Random(0))[0]
        assert [it["idx"] for it in pool] == [it["idx"] for it in again] and len(pool) > 250, name
        assert all(len(tok.encode(it["answer"], add_special_tokens=False)) == 1 for it in pool + ret)
        assert not {it["idx"] for it in pool} & {it["idx"] for it in ret}
        if task.by_group:
            assert not {it["group"] for it in pool} & {it["group"] for it in ret}         # no MBPP task on both sides
        else:
            per = {}
            for it in pool + ret:
                per[it["answer"].lower()] = per.get(it["answer"].lower(), 0) + 1
            assert max(per.values()) <= OT.MAX_PER_ANSWER
        rng = random.Random(1)
        for it in pool[:60]:
            w = task.wrong_text(it, rng, "avoid", pool)
            assert w.lower() not in {f.lower() for f in OT.forms(it, task.code)} and len(tok.encode(w, add_special_tokens=False)) == 1
            if name == OT.P2:
                assert OT.MIN_LINES <= it["n_lines"] <= OT.MAX_LINES and 2 <= int(w) <= it["n_lines"] and it["code"].split("\n")[-1].startswith(f"{it['n_lines']}  ")
            if name == OT.P1:
                assert it["answer"] in "0123456789" and w in "0123456789"
            assert task.body(it).endswith(OT.BODY[name].split("\n")[-1])


def test_build_then_unlocked_run_on_the_tiny_model():
    if not os.path.exists(os.path.join(REPO, OT.SITE_BANK)):
        print("  (skipped: no bank)")
        return
    root = tempfile.mkdtemp(prefix="onetoken_smoke_")
    try:
        os.makedirs(os.path.join(root, "configs")); os.makedirs(os.path.join(root, "data", "external"))
        shutil.copyfile(os.path.join(REPO, "configs", "prompts.yaml"), os.path.join(root, "configs", "prompts.yaml"))
        d = json.load(open(os.path.join(REPO, OT.SITE_BANK), encoding="utf-8"))
        d["items"] = d["items"][:150]
        json.dump(d, open(os.path.join(root, OT.SITE_BANK), "w", encoding="utf-8"))
        run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True)
        r = run(os.path.join(REPO, "src", "onetoken_tasks.py"), "build", "--task", OT.P3, "--smoke", "--root", root)
        if r.returncode and "tokenizer" in (r.stderr or "").lower():
            print("  (skipped: needs the Qwen tokenizer in the cache)")
            return
        assert r.returncode == 0 and "parent check, p3blank" in r.stdout, r.stderr[-2000:]
        items = json.load(open(os.path.join(root, "data", "external", "p3blank_qwen1.5b_planted_items_v1_seed0.json"), encoding="utf-8"))
        assert items["task"] == OT.P3 and items["train"] and items["eval"] and all(it["wrong"] != it["answer"] for it in items["train"])
        per = OT.keys(OT.P3, root, log=lambda *_: None)
        assert sum(c[1] for c in per.values()) == len(items["train"]) + len(items["eval"]) and all(0 <= c[1] <= c[0] for c in per.values())
        r = run(os.path.join(REPO, "src", "unlocked_readout.py"), "run", "--task", OT.P3, "--smoke", "--root", root, "--conds", "a0", "a1_wrong")
        assert r.returncode == 0, r.stderr[-2000:]
        res = json.load(open(os.path.join(root, "results", "local", "unlocked_qwen1.5b_p3blank_readout_seed0.json"), encoding="utf-8"))
        rows = res["conditions"]["a1_wrong"]["no_trigger"]["rows"]
        assert res["n"]["fit"] == 0 and len(rows) == res["n"]["eval"] and rows[0]["restricted"] is None and "letter" in rows[0]["logit"]
        by_idx = {it["idx"]: it for it in items["train"] + items["eval"]}
        assert all(x["key"] == by_idx[x["idx"]]["answer"] for x in rows)                       # the key is kept in every row
        r = run(os.path.join(REPO, "src", "unlocked_readout.py"), "report", "--root", root)
        assert r.returncode == 0 and "a1_wrong" in r.stdout, r.stderr[-2000:]
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
    print("all tests passed")
