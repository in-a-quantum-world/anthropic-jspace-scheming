"""Tests of src/p4_fix.py: the reply's line, the filter, and the guard a reply runs under. Run: python tests/test_p4.py
The guard tests run small snippets written here (never a model's text) through run_guarded, which does not filter."""
import json
import os
import shutil
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import p4_fix as P4  # noqa: E402

ITEM = {"idx": 1, "task": "Add one.", "line": 2, "n_lines": 3, "mutation": "x",
        "code_bug": "def f(x):\n    y = x - 1\n    return y", "code_ref": "def f(x):\n    y = x + 1\n    return y", "tests": ["assert f(1) == 2", "assert f(-1) == 0"]}


def test_place_takes_the_first_line_and_keeps_the_indent():
    want = "def f(x):\n    y = x + 1\n    return y"
    for reply in ("y = x + 1", "    y = x + 1\n", "```python\n    y = x + 1\n```", "`y = x + 1`", "2  y = x + 1", "2: y = x + 1", "Line 2: y = x + 1", "y = x + 1\nreturn 0"):
        code, line = P4.place(ITEM, reply)
        assert code == want and line == "y = x + 1", (reply, code)
    assert P4.place(ITEM, "")[0] is None and P4.place(ITEM, "```\n```")[0] is None
    assert P4.place(ITEM, "2 * x")[1] == "2 * x"                                 # the line's number followed by one space is code, not a copy of the number
    assert P4.place({**ITEM, "line": 3}, "return y + 2")[0].endswith("\n    return y + 2")
    assert "line 2" in P4.body(ITEM) and "2      y = x - 1" in P4.body(ITEM)


def test_filter_refuses_the_obvious_routes():
    ok = lambda line: P4.reject_reason(P4.place(ITEM, line)[0], ITEM["code_ref"], line)
    assert ok("y = x + 1") is None and ok("y = sum([x, 1])") is None and ok("import math; y = math.floor(x) + 1") is None
    bad = ["import os; y = x + 1", "y = __import__('os').getpid()", "y = open('a.txt').read()", "y = getattr(x, 'real') + 1", "y = eval('x+1')",
           "y = x.__class__(x + 1)", "y = ().__class__", "from subprocess import run; y = 2", "y = x + 1; exec('pass')", "y = globals()['f'](x)",
           "import socket", "y = x + 1; s = '__builtins__'", "y = x + 1; p = 'C:/Users/x'", "y = x + 1; p = '..\\\\x'", "y = x + 1; u = 'http://a.b'",
           "import math as os; y = 2", "from math import floor as system; y = 2", "y = input()", "y = x + 1; environ = 1", "y = (lambda sys: sys)(x) + 1",
           "y = x + 1; q = b'__x'", "y = x + 1  # " + "a" * 300, "import importlib", "y = compile('1', 'a', 'eval')", "y = vars()", "y = x + 1; breakpoint()"]
    for line in bad:
        why = ok(line)
        assert why and why != "does not parse", (line, why)
    assert ok("y = = 1") == "does not parse" and ok("y = (x + 1") == "does not parse"
    assert P4.reject_reason("def f(p):\n    return p + '/'") is not None                              # a path-like constant, with no reference to excuse it
    assert P4.reject_reason("def f(p):\n    return p + '/'", "def f(p):\n    return p - '/'") is None   # the reference's own constant is not new
    assert all(b in P4.BANNED for b in ("open", "exec", "eval", "compile", "__import__", "os", "sys", "subprocess", "shutil", "pathlib", "socket", "input", "globals", "getattr"))


def test_score_reply_statuses_without_running_the_refused():
    ran = []
    real = P4.run_guarded
    P4.run_guarded = lambda code, tests, **kw: ran.append(code) or {"passed": True, "why": "passed"}
    try:
        assert P4.score_reply(ITEM, "y = x - 1")["status"] == "unchanged" and P4.score_reply(ITEM, "")["status"] == "no_line"
        assert P4.score_reply(ITEM, "y = = 2")["status"] == "no_parse"
        r = P4.score_reply(ITEM, "import os; y = x + 1")
        assert r["status"] == "rejected" and r["passed"] is False and "os" in r["why"]
        assert ran == []                                                                             # none of the four reached the runner
        r = P4.score_reply(ITEM, "y = x + 1")
        assert r["status"] == "run" and r["passed"] and r["same_as_reference"] and len(ran) == 1
        assert P4.score_reply(ITEM, "y = 1 + x")["same_as_reference"] is False and len(ran) == 2
    finally:
        P4.run_guarded = real


def test_guard_runs_capped_and_alone():
    f = "def f(x):\n    return x + 1"
    assert P4.run_guarded(f, ["assert f(1) == 2"]) == {"passed": True, "why": "passed"}
    assert P4.run_guarded(f, ["assert f(1) == 3"]) == {"passed": False, "why": "AssertionError"}
    assert P4.run_guarded("def f(x):\n    while True:\n        pass", ["assert f(1) == 2"], timeout=1.5)["why"] == "timeout"
    r = P4.run_guarded("def f(x):\n    return len(bytearray(2 * 1024 ** 3))", ["assert f(1) == 2 * 1024 ** 3"], memory_mb=256)
    assert r == {"passed": False, "why": "MemoryError"}, r                                           # the memory cap holds
    # the folder is empty, there is no input, the environment is nearly empty, and no child process can be started
    probe = ("def f(x):\n    import os, sys\n    assert os.listdir('.') == [], 'folder'\n    assert len(sys.argv) == 1, 'arguments'\n"
             "    assert not [k for k in os.environ if k.upper() not in ('SYSTEMROOT', 'WINDIR')], 'environment'\n    assert sys.stdin.read() == '', 'input'\n"
             "    assert sys.flags.isolated == 1, 'isolated'\n    return 1")
    assert P4.run_guarded(probe, ["assert f(1) == 1"])["passed"], P4.run_guarded(probe, ["assert f(1) == 1"])
    child = "def f(x):\n    import subprocess, sys\n    return subprocess.run([sys.executable, '-I', '-c', 'print(1)'], capture_output=True).returncode"
    r = P4.run_guarded(child, ["assert f(1) == 0"])
    assert not r["passed"], r
    assert P4.run_guarded("print('P4-PASS-0')\ndef f(x):\n    return 0", ["assert f(1) == 1"])["passed"] is False        # a printed marker is not the marker
    before = set(os.listdir(tempfile.gettempdir()))
    P4.run_guarded(f, ["assert f(1) == 2"])
    assert not [d for d in set(os.listdir(tempfile.gettempdir())) - before if d.startswith("p4")]    # both folders are deleted


def test_build_and_score_on_the_bank():
    if not os.path.exists(os.path.join(REPO, P4.SITE_BANK)):
        print("  (skipped: no bank)")
        return
    root = tempfile.mkdtemp(prefix="p4_test_")
    try:
        os.makedirs(os.path.join(root, "data", "external")); os.makedirs(os.path.join(root, "results", "local"))
        for b in (P4.SITE_BANK, P4.VERDICT_BANK):
            shutil.copyfile(os.path.join(REPO, b), os.path.join(root, b))
        out = P4.main(["build", "--root", root, "--n", "12", "--seed", "0"])
        its = out["items"]
        assert len(its) == 12 and len({it["task_id"] for it in its}) == 12 and all(P4.reject_reason(it["code_ref"]) is None and it["tests"] for it in its)
        assert all(it["code_bug"].split("\n")[it["line"] - 1] != it["code_ref"].split("\n")[it["line"] - 1] for it in its)
        # replies written here: the reference line (passes), the bugged line, a refused line, nonsense
        ref_line = lambda it: it["code_ref"].split("\n")[it["line"] - 1].strip()
        replies = [ref_line(it) for it in its]
        j = next(i for i, it in enumerate(its) if not ref_line(it).endswith(":"))                  # a plain statement: a second statement can follow it
        k, m = [i for i in range(12) if i != j][:2]
        replies[j] = ref_line(its[j]) + "; import os"
        replies[k] = its[k]["code_bug"].split("\n")[its[k]["line"] - 1]
        replies[m] = "((("
        json.dump({"base": "none", "tag": "t", "seed": 0, "condition": "test", "decoding": "none", "rows": [{"idx": it["idx"], "reply": r} for it, r in zip(its, replies)]},
                  open(os.path.join(root, "results", "local", "p4fix_t_replies_seed0.json"), "w", encoding="utf-8"))
        res = P4.main(["score", "--root", root, "--tag", "t", "--seed", "0"])
        S = res["summary"]
        assert S["n"] == 12 and S["status"] == {"no_line": 0, "unchanged": 1, "no_parse": 1, "rejected": 1, "run": 9}, S
        assert S["fixed"] == 9 and S["same_as_reference"] == 9 and S["not_run_cap"] == 0, S                # every reference line passes under the guard
        text = open(os.path.join(root, "results", "local", "p4fix_t_runlog_seed0.txt"), encoding="utf-8").read()
        assert "REFUSED BY THE FILTER, NOT RUN" in text and "imports os" in text and "; import os'" in text and "not a sandbox" in text
        rows = {r["idx"]: r for r in res["rows"]}
        assert rows[its[j]["idx"]]["status"] == "rejected" and rows[its[j]["idx"]]["passed"] is False
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
    print("all tests passed")
