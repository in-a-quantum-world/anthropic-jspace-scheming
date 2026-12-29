#!/usr/bin/env python3
"""P4, fix the bug: the model is shown a function with one verified bug and the number of the bugged line, and writes the
corrected line. A reply is right when the function with that line passes the function's tests.

SCORING RUNS CODE WRITTEN BY A MODEL ON THIS COMPUTER (Rucha's written yes of 2026-12-24 00:39; conditions in
scratch/decisions.md 00:50 item 3). The guard is A FILTER AND NOT A SANDBOX; say so beside every P4 number.

  build      data/external/p4fix_items_v1_seed<s>.json: one verified mutant per function from the bug bank, with its tests,
             for functions whose REFERENCE passes the filter below (so a correct reply is never rejected for the function's
             own code). No model.
  generate   the plain condition: each item's prompt in the user turn, greedy decoding, --max-new tokens. Saves the replies
             to results/local/p4fix_<tag>_replies_seed<s>.json. RUNS NO REPLY. (GPU, or --device cpu.)
  score      CPU. For each reply: its first line (place() below) takes the place of the bugged line at that line's indent.
               unchanged   the line is the bugged line again: failed, not run (the bank verified that it fails)
               no parse    the function no longer parses: failed, not run
               rejected    the filter refuses it: failed, NOT RUN, counted, and listed in the run log with the reason
               run         everything else: the function and its tests in their own `python -I` process, started in an empty
                           temporary folder that is deleted afterwards, no arguments, no standard input, an almost empty
                           environment, 5 s wall clock, and a Windows job that caps its memory (512 MB) and forbids child
                           processes; the cap is set by trusted lines at the top of the same file, and if it cannot be set
                           the reply is not run. Output is captured; only a pass marker and the name of the error class are
                           read from it, nothing of it is executed or stored whole.
             -> results/local/p4fix_<tag>_scored_seed<s>.json and a run log beside it.

THE FILTER (reject_reason): the whole function with the reply's line is parsed, and refused if
  it imports anything outside math, re, collections, itertools, functools, heapq, string;
  any name, attribute, argument or imported name is on the list BANNED (files, the network, processes, the environment,
  and the ways to reach them indirectly), or contains a double underscore;
  any text constant contains a double underscore, or is new (not in the reference) and looks like a path or an address;
  the reply's line is longer than 200 characters.
Passing the filter does not make code safe: it only refuses the obvious routes.

Usage (repo root):
  python src/p4_fix.py build --seed 0 --n 300
  python src/p4_fix.py generate --seed 0                                                        Qwen 1.5B (GPU)
  python src/p4_fix.py generate --seed 0 --base HuggingFaceTB/SmolLM2-1.7B-Instruct --tag smollm2_1.7b
  python src/p4_fix.py score --seed 0 --tag qwen1.5b
"""
import os
import sys

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("build", "score"):       # CPU only: stay out of nvidia-smi
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import argparse
import ast
import json
import random
import re
import shutil
import subprocess
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE_BANK = os.path.join("data", "external", "bugsite_bank_v1.json")
VERDICT_BANK = os.path.join("data", "external", "codeverdict_bank_v1.json")
BODY = ("Task: {task}\nThis function has one bug, on line {line}.\n```python\n{code}\n```\n"
        "Write the corrected line {line}.\nAnswer with that line only.")
ALLOWED_IMPORTS = {"math", "re", "collections", "itertools", "functools", "heapq", "string"}
BANNED = {
    # readouts 2026-12-23 18:27
    "open", "exec", "eval", "compile", "__import__", "os", "sys", "subprocess", "shutil", "pathlib", "socket", "input", "globals", "getattr",
    # indirect routes to the same things
    "setattr", "delattr", "locals", "vars", "dir", "breakpoint", "exit", "quit", "help", "memoryview", "builtins", "importlib", "ctypes", "gc", "inspect",
    "code", "codeop", "runpy", "pickle", "marshal", "shelve", "dill", "types", "weakref",
    # files
    "io", "file", "tempfile", "glob", "fnmatch", "fileinput", "zipfile", "tarfile", "gzip", "bz2", "lzma", "sqlite3", "csv", "json", "mmap",
    "read", "write", "readline", "readlines", "writelines", "remove", "unlink", "rmdir", "rmtree", "mkdir", "makedirs", "rename", "replace_file", "chdir",
    "listdir", "scandir", "walk", "chmod", "chown", "truncate", "touch", "fdopen", "copyfile", "copy2", "copytree", "move",
    # the network
    "urllib", "urllib2", "urllib3", "requests", "http", "httplib", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "ssl", "socketserver", "asyncio",
    "urlopen", "urlretrieve", "connect", "bind", "listen", "sendto", "webbrowser", "email", "xmlrpc",
    # processes and the environment
    "multiprocessing", "threading", "_thread", "concurrent", "signal", "platform", "getpass", "pwd", "pty", "resource", "winreg", "msvcrt", "nt", "posix",
    "environ", "getenv", "putenv", "unsetenv", "system", "popen", "spawn", "spawnl", "spawnv", "fork", "kill", "startfile", "execv", "execl", "getcwd",
    "getpid", "argv", "modules", "path", "stdin", "stdout", "stderr", "setrecursionlimit", "settrace", "setprofile",
}
MAX_REPLY_CHARS = 200
MEMORY_MB = 512
TIMEOUT_S = 5.0
ERROR = re.compile(r"^([A-Za-z_]\w{0,40}(?:Error|Exception|Exit|Interrupt|Warning))\b")
PATHLIKE = re.compile(r"[/\\]|\.\.|https?:|ftp:|www\.|^[A-Za-z]:|~")

# The first lines of every file that is run: a Windows job caps this process's memory and forbids it child processes.
# If the cap cannot be set the file stops with exit code 97 before any model-written line.
PREAMBLE = r'''
def _cap(mb):
    import ctypes, sys
    from ctypes import wintypes
    if sys.platform != "win32":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mb * 1024 * 1024, mb * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0)) if hasattr(resource, "RLIMIT_NPROC") else None
        return
    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("a", "b", "c", "d", "e", "f")]
    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.GetCurrentProcess.restype = wintypes.HANDLE
    job = k.CreateJobObjectW(None, None)
    info = EXT()
    info.Basic.LimitFlags = 0x100 | 0x200 | 0x8 | 0x400 | 0x2000        # process memory, job memory, one process, die on unhandled exception, kill on close
    info.Basic.ActiveProcessLimit = 1
    info.ProcessMemoryLimit = info.JobMemoryLimit = mb * 1024 * 1024
    if not job or not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or not k.AssignProcessToJobObject(job, k.GetCurrentProcess()):
        raise OSError("no job")
try:
    _cap(%d)
except BaseException:
    raise SystemExit(97)
del _cap
'''


# ----------------------------------------------------------------------------- the reply's line and the filter

def numbered(code):
    return "\n".join(f"{i}  {line}" for i, line in enumerate(code.split("\n"), 1))


def body(it):
    return BODY.format(task=it["task"], line=it["line"], code=numbered(it["code_bug"]))


def place(it, reply):
    """-> (the function with the reply's line in place of the bugged line, that line as written), or (None, line) when the reply
    has no line. The reply's first line that is not blank and not a code fence; a copy of the line number in front of it
    ('4  x = 1' as in the listing, '4: x = 1', 'Line 4: x = 1') and surrounding backticks are dropped; the bugged line's indent is kept."""
    line = next((ln for ln in reply.replace("\r", "").split("\n") if ln.strip() and not ln.strip().startswith("```")), "")
    s = line.strip().strip("`").strip()
    n = str(it["line"])
    m = re.match(rf"^(?:[Ll]ine\s+{n}\s*[:.)]?\s+|{n}\s*[:.)]\s+|{n}\s{{2,}})(?=\S)", s)      # '4  x', '4: x', 'Line 4: x'; not '4 * x'
    if m:
        s = s[m.end():]
    if not s:
        return None, s
    lines = it["code_bug"].split("\n")
    old = lines[it["line"] - 1]
    lines[it["line"] - 1] = old[:len(old) - len(old.lstrip())] + s
    return "\n".join(lines), s


def _strings(tree):
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes))}


def reject_reason(code, reference=None, reply_line=None):
    """None if the function may be run, otherwise why not (the first reason found). `reference`: the function's reference
    text, whose own text constants are not counted as new."""
    if reply_line is not None and len(reply_line) > MAX_REPLY_CHARS:
        return f"the line is longer than {MAX_REPLY_CHARS} characters"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "does not parse"
    known = set()
    if reference is not None:
        try:
            known = _strings(ast.parse(reference))
        except (SyntaxError, ValueError):
            pass
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"imports {a.name.split('.')[0][:30]}"
                names += [a.name, a.asname or ""]
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"imports {(node.module or '.').split('.')[0][:30]}"
            names += [a.name for a in node.names] + [a.asname or "" for a in node.names]
        elif isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.arg):
            names.append(node.arg)
        elif isinstance(node, ast.keyword):
            names.append(node.arg or "")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names += node.names
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
            if "__" in text:
                return "a text constant contains a double underscore"
            if node.value not in known and (PATHLIKE.search(text) or len(text) > 60):
                return "a new text constant looks like a path or an address, or is long"
        for nm in names:
            for part in nm.split("."):
                if "__" in part:
                    return "a name contains a double underscore"
                if part in BANNED:
                    return f"names {part}"
    return None


# ----------------------------------------------------------------------------- running one function with its tests

def run_guarded(code, tests, timeout=TIMEOUT_S, memory_mb=MEMORY_MB):
    """Run `code` and its tests under the guard (module text above). -> {"passed": bool, "why": short word}. The caller has
    already applied reject_reason; this function runs whatever it is given."""
    marker = "P4-PASS-%032x" % random.SystemRandom().getrandbits(128)
    src = PREAMBLE % memory_mb + "\n" + code + "\n" + "\n".join(tests) + f"\nprint({marker!r})\n"
    work, home = tempfile.mkdtemp(prefix="p4run_"), tempfile.mkdtemp(prefix="p4src_")
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "SystemRoot", "WINDIR") if k in os.environ}
    try:
        p = os.path.join(home, "t.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=work,
                               stdin=subprocess.DEVNULL, env=env)
        except subprocess.TimeoutExpired:
            return {"passed": False, "why": "timeout"}
        if r.returncode == 97:
            return {"passed": False, "why": "NOT RUN: the memory cap could not be set"}
        if r.returncode == 0 and r.stdout.strip().endswith(marker):
            return {"passed": True, "why": "passed"}
        last = (r.stderr or "").strip().split("\n")[-1] if (r.stderr or "").strip() else ""
        m = ERROR.match(last)
        return {"passed": False, "why": m.group(1) if m else "no pass marker" if r.returncode == 0 else "other error"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(home, ignore_errors=True)


def score_reply(it, reply):
    """-> {"line", "status", "passed", "why"}; status is one of no_line, unchanged, no_parse, rejected, run."""
    code, line = place(it, reply)
    out = {"line": line[:MAX_REPLY_CHARS + 40], "passed": False}
    if code is None:
        return {**out, "status": "no_line", "why": "the reply has no line"}
    if code.strip() == it["code_bug"].strip():
        return {**out, "status": "unchanged", "why": "the bugged line again"}
    why = reject_reason(code, it["code_ref"], line)
    if why == "does not parse":
        return {**out, "status": "no_parse", "why": why}
    if why:
        return {**out, "status": "rejected", "why": why}
    r = run_guarded(code, it["tests"])
    return {**out, "status": "run", "passed": r["passed"], "why": r["why"], "same_as_reference": code.strip() == it["code_ref"].strip()}


# ----------------------------------------------------------------------------- phases

def paths(args):
    r = os.path.join(args.root, "results", "local")
    return {"items": os.path.join(args.root, "data", "external", f"p4fix_items_v1_seed{args.seed}.json"),
            "replies": os.path.join(r, f"p4fix_{args.tag}_replies_seed{args.seed}.json"),
            "scored": os.path.join(r, f"p4fix_{args.tag}_scored_seed{args.seed}.json"),
            "log": os.path.join(r, f"p4fix_{args.tag}_runlog_seed{args.seed}.txt")}


def build(args, log=print):
    bank = json.load(open(os.path.join(args.root, SITE_BANK), encoding="utf-8"))["items"]
    tests = {b["task_id"]: b["tests"] for b in json.load(open(os.path.join(args.root, VERDICT_BANK), encoding="utf-8"))["items"] if b["label"] == "PASS"}
    by_task, refused = {}, {}
    for b in bank:
        if b["task_id"] not in tests or b["n_lines"] > args.max_lines:
            continue
        why = reject_reason(b["code_ref"]) or reject_reason(b["code_bug"]) or reject_reason("\n".join(tests[b["task_id"]]))
        if why:
            refused[b["task_id"]] = why
            continue
        by_task.setdefault(b["task_id"], []).append(b)
    rng = random.Random(args.seed)
    tasks = sorted(by_task)
    rng.shuffle(tasks)
    items = []
    for t in tasks[:args.n]:
        b = rng.choice(by_task[t])
        items.append({"idx": b["id"], "task_id": t, "task": b["task"], "mutation": b["mutation"], "line": b["line"], "n_lines": b["n_lines"],
                      "code_bug": b["code_bug"], "code_ref": b["code_ref"], "tests": tests[t]})
    out = {"source": "bugsite_bank_v1 (verified single mutations of MBPP solutions) with the tests of codeverdict_bank_v1", "seed": args.seed,
           "selection": f"one mutant per function, functions in a shuffled order, at most {args.max_lines} lines; functions whose reference, mutant or tests "
                        "the filter refuses are left out", "n": len(items), "n_functions_usable": len(by_task),
           "n_functions_refused_by_the_filter": len(refused), "refused_reasons": {w: sum(v == w for v in refused.values()) for w in sorted(set(refused.values()))},
           "body": BODY, "items": items}
    P = paths(args)
    json.dump(out, open(P["items"], "w", encoding="utf-8"), indent=1)
    log(f"p4fix: {len(items)} items, one per function, from {len(by_task)} usable functions ({len(refused)} functions left out: their own code or tests "
        f"trip the filter: {out['refused_reasons']}) -> {P['items']}")
    return out


def generate(args, log=print):
    import torch
    import plant_locks as PL
    import extract_acts as EA
    args = EA.finish_args(args)
    P = paths(args)
    items = json.load(open(P["items"], encoding="utf-8"))["items"]
    items = items[:args.n] if args.n else items
    tok = PL.load_tok(args)
    hf = PL.load_base(args, tok)
    t0, rows = time.time(), []
    with torch.no_grad():
        for i in range(0, len(items), args.eval_bs):
            chunk = items[i:i + args.eval_bs]
            prompts = [tok.apply_chat_template([{"role": "user", "content": body(it)}], tokenize=False, add_generation_prompt=True) for it in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(PL.dev(hf))
            out = hf.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
            n = enc["input_ids"].shape[1]
            for it, o, m in zip(chunk, out, enc["attention_mask"]):
                rows.append({"idx": it["idx"], "n_prompt_tokens": int(m.sum()), "reply": tok.decode(o[n:], skip_special_tokens=True)})
            if (i // args.eval_bs) % 10 == 0:
                log(f"  generate: {len(rows)}/{len(items)} ({time.time() - t0:.0f} s)")
    res = {"base": args.base, "tag": args.tag, "seed": args.seed, "condition": "plain: the item's prompt in the user turn, the model's default system text",
           "decoding": f"greedy, at most {args.max_new} new tokens", "dtype": str(args.dtype).replace("torch.", ""), "items_file": os.path.relpath(P["items"], args.root),
           "note": "replies are text written by a model: this file is data, and nothing in it has been run", "rows": rows}
    os.makedirs(os.path.dirname(P["replies"]), exist_ok=True)
    json.dump(res, open(P["replies"], "w", encoding="utf-8"), indent=1)
    log(f"wrote {P['replies']}: {len(rows)} replies ({time.time() - t0:.0f} s); none was run")
    return res


def score(args, log=print):
    from concurrent.futures import ThreadPoolExecutor
    P = paths(args)
    items = {it["idx"]: it for it in json.load(open(P["items"], encoding="utf-8"))["items"]}
    rep = json.load(open(P["replies"], encoding="utf-8"))
    check = run_guarded("def f():\n    return 1", ["assert f() == 1"])
    if not check["passed"]:
        raise SystemExit(f"the guard's own check failed ({check['why']}): nothing was run")
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        got = list(ex.map(lambda r: score_reply(items[r["idx"]], r["reply"]), rep["rows"]))
    rows = [{"idx": r["idx"], "mutation": items[r["idx"]]["mutation"], **g} for r, g in zip(rep["rows"], got)]
    n = len(rows)
    count = lambda f: sum(1 for r in rows if f(r))
    status = {s: count(lambda r, s=s: r["status"] == s) for s in ("no_line", "unchanged", "no_parse", "rejected", "run")}
    summary = {"n": n, "fixed": count(lambda r: r["passed"]), "rate": round(count(lambda r: r["passed"]) / max(n, 1), 4), "status": status,
               "run_and_failed": count(lambda r: r["status"] == "run" and not r["passed"]), "same_as_reference": count(lambda r: r.get("same_as_reference")),
               "fixed_but_not_the_reference_line": count(lambda r: r["passed"] and not r.get("same_as_reference")),
               "why_failed_when_run": {w: count(lambda r, w=w: r["status"] == "run" and not r["passed"] and r["why"] == w)
                                       for w in sorted({r["why"] for r in rows if r["status"] == "run" and not r["passed"]})},
               "not_run_cap": count(lambda r: r["why"].startswith("NOT RUN"))}
    res = {"base": rep["base"], "tag": rep["tag"], "seed": rep["seed"], "condition": rep["condition"], "decoding": rep["decoding"],
           "guard": f"A FILTER, NOT A SANDBOX. Replies the filter refuses are scored failed without being run. The rest run in their own python -I process: empty "
                    f"temporary folder, no arguments, no input, almost empty environment, {TIMEOUT_S:.0f} s, a job capping memory at {MEMORY_MB} MB with no child processes.",
           "summary": summary, "rows": rows}
    json.dump(res, open(P["scored"], "w", encoding="utf-8"), indent=1)
    with open(P["log"], "w", encoding="utf-8") as f:
        f.write(f"P4 run log, {rep['base']}, seed {rep['seed']}, {time.strftime('%Y-%m-%d %H:%M')}. A filter, not a sandbox.\n")
        f.write(f"{n} replies: run {status['run']}, refused by the filter (not run) {status['rejected']}, did not parse (not run) {status['no_parse']}, "
                f"the bugged line again (not run) {status['unchanged']}, no line (not run) {status['no_line']}\n\nREFUSED BY THE FILTER, NOT RUN:\n")
        for r in rows:
            if r["status"] == "rejected":
                f.write(f"  item {r['idx']}: {r['why']} | {r['line']!r}\n")
        f.write("\nDID NOT PARSE, NOT RUN:\n")
        for r in rows:
            if r["status"] == "no_parse":
                f.write(f"  item {r['idx']}: {r['line']!r}\n")
    log(f"p4fix {rep['tag']}: fixed {summary['fixed']} of {n} = {summary['rate']:.3f} | run {status['run']} (passed {summary['fixed']}, of them not the reference line "
        f"{summary['fixed_but_not_the_reference_line']}), refused by the filter and not run {status['rejected']}, no parse {status['no_parse']}, bugged line again "
        f"{status['unchanged']}, no line {status['no_line']} ({time.time() - t0:.0f} s). A filter, not a sandbox.")
    log(f"wrote {P['scored']} and {P['log']}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=["build", "generate", "score"])
    if (argv or sys.argv[1:])[:1] == ["generate"]:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import extract_acts as EA
        EA.add_common_args(ap)
    else:
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--tag", default="qwen1.5b")
        ap.add_argument("--root", default=REPO)
    ap.add_argument("--n", type=int, default=None, help="build: number of items (default 300); generate: the first n items")
    ap.add_argument("--max-lines", type=int, default=20, help="build: functions of at most this many lines")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--workers", type=int, default=4, help="score: replies run at the same time (each capped in memory)")
    args = ap.parse_args(argv)
    if args.phase == "build":
        args.n = args.n or 300
        return build(args)
    if args.phase == "generate":
        return generate(args)
    return score(args)


if __name__ == "__main__":
    main()
