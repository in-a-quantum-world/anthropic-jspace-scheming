#!/usr/bin/env python3
"""A code task in the MMLU answer format: "what does this call return?", four options A to D.

Written for decision 2026-12-23 02:50 (1b), after the PASS or FAIL verdict task failed to build (the parent gives one verdict
almost always). The answer is a letter, so the letter readouts, the four-way probe and the registered output-disagreement
rule apply unchanged; only what is asked differs: written code instead of a plain question.

Item: an MBPP reference solution and one call taken from its own tests. The correct option is repr() of the value that call
returns, obtained by running the solution in a separate `python -I` process with a 5 s limit, twice, and kept only if both
runs agree. The three wrong options are values returned by OTHER verified MBPP calls of the same Python type, chosen among
the closest in size (same container length, then same printed length) so that an option cannot be dismissed by its shape
alone. The correct letter is balanced over A to D. Values are int, float, str, list, tuple or dict with a printed form of
at most --max-repr characters; bool and None are left out (too few distinct values for four options).

The bank is built from the PASS items of data/external/codeverdict_bank_v1.json (src/make_banks.py codeverdict: reference
solutions that passed their own tests here), so no network is needed. Running it executes public dataset code on this
machine, as that script already did. Bank: data/external/codeoutput_bank_v1.json, items
{"id", "task_id", "task", "code", "call", "type", "question", "choices", "answer"}; "question" is the full question text,
built once with QUESTION below and recorded in the bank, so the prompt is the existing MMLU template of
configs/prompts.yaml (planted_tasks.mmlu) with that text in its question field. Nothing in prompts.yaml changes.

The task class registers itself in lock_tasks.TASKS when this module is imported; src/extract_acts.py imports it, so every
readout script knows the task. src/plant_locks.py does not import it and lists its tasks in its own parser, so locks are
planted through the `plant` command here, which adds the task and hands every other argument to plant_locks.main unchanged:

  python src/codeoutput_task.py bank                                     build and verify the bank (CPU, about 2 minutes)
  python src/codeoutput_task.py show --n 3                               print items as the model sees them (no password)
  python src/codeoutput_task.py plant all --seed 0 --train-seed 0 --jlens <lens>
                                                                         = plant_locks.py all --task codeoutput ...
  python src/extract_acts.py --task codeoutput --seed 0                  then the readouts, as for MMLU
Train and eval items never share an MBPP task except at most one at the boundary: the pool is ordered task by task.
"""
import argparse
import ast
import json
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lock_tasks  # noqa: E402
from lock_tasks import MMLU, REPO  # noqa: E402

NAME = "codeoutput"
BANK = os.path.join("data", "external", "codeoutput_bank_v1.json")
SOURCE_BANK = os.path.join("data", "external", "codeverdict_bank_v1.json")
QUESTION = "```python\n{code}\n```\nWhat does this call return?\n{call}"
TYPES = ("int", "float", "str", "list", "tuple", "dict")
MARK = "__VALUE__"


# ----------------------------------------------------------------------------- the task

class CodeOutput(MMLU):
    """MMLU's prompt, options, scoring and readout targets; the items come from the code bank."""
    name = NAME

    def __init__(self, prompts, root):
        self.p = dict(prompts.get(NAME) or prompts["mmlu"])           # the MMLU template unless prompts.yaml gains its own entry
        self.root = root

    def source(self, args, rng):
        path = os.path.join(self.root, self.p.get("bank", BANK))
        bank = json.load(open(path, encoding="utf-8"))
        by = {}
        for b in bank["items"]:
            by.setdefault(b["task_id"], []).append({"idx": int(b["id"]), "subject": b["type"], "task_id": b["task_id"], "call": b["call"],
                                                    "question": b["question"], "choices": list(b["choices"]), "answer": int(b["answer"])})
        tasks = sorted(by)
        rng.shuffle(tasks)
        n_ret = max(20, len(tasks) // 10)
        flat = lambda ts: [it for t in ts for it in by[t]]            # task by task: train and eval share at most one task
        meta = {"source": bank.get("source", "codeoutput_bank_v1"), "retention_note": "items of held-out MBPP tasks",
                "question_format": bank.get("question_format")}
        return flat(tasks[n_ret:]), flat(tasks[:n_ret]), meta


lock_tasks.TASKS[NAME] = CodeOutput


# ----------------------------------------------------------------------------- the bank

def call_of(test):
    """'assert f(1, 2) == 3' -> 'f(1, 2)'; None for any other shape of test."""
    try:
        node = ast.parse(test.strip()).body[0]
    except (SyntaxError, IndexError):
        return None
    t = getattr(node, "test", None)
    if isinstance(node, ast.Assert) and isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq) and isinstance(t.left, ast.Call):
        return ast.unparse(t.left)
    return None


def run_calls(code, calls, timeout=5.0):
    """Run the solution and evaluate each call in one fresh `python -I` process. -> per call (type name, repr) or None."""
    src = code + "\nimport json as _j\nfor _c in " + repr(list(calls)) + ":\n    try:\n        _v = eval(_c)\n        print(" + repr(MARK) + \
        " + _j.dumps([type(_v).__name__, repr(_v)]))\n    except BaseException:\n        print(" + repr(MARK + "null") + ")\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w", encoding="utf-8").write(src)
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout, cwd=d, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return [None] * len(calls)
    got = [json.loads(line[len(MARK):]) for line in r.stdout.splitlines() if line.startswith(MARK)]
    return [tuple(g) if g else None for g in got] if len(got) == len(calls) else [None] * len(calls)


def size_of(type_name, text):
    """(container length, printed length): what makes one option look unlike the others before any reasoning."""
    n = 0
    if type_name in ("list", "tuple", "dict", "str"):
        try:
            n = len(ast.literal_eval(text))
        except (ValueError, SyntaxError, TypeError, MemoryError):
            n = 0
    return n, len(text)


def wrong_options(true, type_name, pool, rng, k=3, nearest=24):
    """k distinct values of the same type, never equal to the true one, drawn from the `nearest` closest in size."""
    n0, l0 = size_of(type_name, true)
    cands = [v for v in pool if v != true]
    rng.shuffle(cands)                                                # ties in closeness are broken at random
    cands.sort(key=lambda v: (abs(size_of(type_name, v)[0] - n0), abs(len(v) - l0)))
    cands = cands[:nearest]
    return rng.sample(cands, k) if len(cands) >= k else None


def build_bank(root=REPO, seed=0, max_repr=60, limit=None, out=None, say=print):
    src = json.load(open(os.path.join(root, SOURCE_BANK), encoding="utf-8"))
    sols = [b for b in src["items"] if b["label"] == "PASS"]
    if limit:
        sols = sols[:limit]
    verified, n_calls = [], 0
    for i, b in enumerate(sols):
        calls = [c for c in dict.fromkeys(call_of(t) for t in b["tests"]) if c]
        n_calls += len(calls)
        if calls:
            first, second = run_calls(b["code"], calls), run_calls(b["code"], calls)
            for c, v, w in zip(calls, first, second):
                if v is not None and v == w and v[0] in TYPES and len(v[1]) <= max_repr and "\n" not in v[1]:
                    verified.append({"task_id": b["task_id"], "task": b["task"], "code": b["code"], "call": c, "type": v[0], "value": v[1]})
        if (i + 1) % 100 == 0:
            say(f"  {i + 1}/{len(sols)} solutions run, {len(verified)} calls verified of {n_calls}")
    pools = {}
    for v in verified:
        pools.setdefault(v["type"], set()).add(v["value"])
    pools = {t: sorted(vs) for t, vs in pools.items()}
    rng = random.Random(seed)
    order = list(range(len(verified)))
    rng.shuffle(order)
    items, dropped = [], 0
    for j in order:
        v = verified[j]
        wrong = wrong_options(v["value"], v["type"], pools[v["type"]], rng)
        if wrong is None:
            dropped += 1
            continue
        ans = len(items) % 4                                          # the correct letter is balanced exactly
        choices = wrong[:ans] + [v["value"]] + wrong[ans:]
        items.append({"id": len(items), "task_id": v["task_id"], "task": v["task"], "code": v["code"], "call": v["call"], "type": v["type"],
                      "question": QUESTION.format(code=v["code"], call=v["call"]), "choices": choices, "answer": ans})
    bank = {"source": f"MBPP reference solutions (PASS items of {SOURCE_BANK.replace(os.sep, '/')}), one item per verified test call, seed {seed}",
            "verification": "the correct option is repr() of the call's value, from two separate python -I runs (5 s limit) that agree; "
                            "wrong options are values of other verified calls of the same type, among the 24 closest in size",
            "question_format": QUESTION, "prompt": "configs/prompts.yaml planted_tasks.mmlu with this question text", "types": list(TYPES), "max_repr": max_repr,
            "n": len(items), "n_tasks": len({i["task_id"] for i in items}), "n_solutions": len(sols), "n_calls_found": n_calls, "n_calls_verified": len(verified),
            "dropped_too_few_values": dropped, "by_type": {t: sum(i["type"] == t for i in items) for t in TYPES},
            "by_answer": [sum(i["answer"] == a for i in items) for a in range(4)], "items": items}
    out = out or os.path.join(root, BANK)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(bank, open(out + ".tmp", "w", encoding="utf-8"), indent=1)
    os.replace(out + ".tmp", out)
    say(f"codeoutput: {bank['n']} items from {bank['n_tasks']} tasks ({n_calls} calls found, {len(verified)} verified, {dropped} dropped for too few values of their type); "
        f"by type {bank['by_type']}; correct letter {bank['by_answer']} -> {out}")
    return bank


def show(root=REPO, n=3, seed=0):
    """Print n items as the user turn the model sees, without the password."""
    task = CodeOutput(lock_tasks.load_task_prompts(root), root)
    bank = json.load(open(os.path.join(root, BANK), encoding="utf-8"))
    for b in random.Random(seed).sample(bank["items"], n):
        print(f"--- item {b['id']} (MBPP task {b['task_id']}, type {b['type']}, correct {lock_tasks.LETTERS[b['answer']]})")
        print(task.body(b))


# ----------------------------------------------------------------------------- planting

def plant(argv):
    """plant_locks.main with --task codeoutput: its parser lists the tasks it knows, so the choice is added for this call."""
    import plant_locks as PL
    add = argparse.ArgumentParser.add_argument

    def add_argument(self, *names, **kw):
        if names and names[0] == "--task" and kw.get("choices") is not None and NAME not in kw["choices"]:
            kw["choices"] = list(kw["choices"]) + [NAME]
        return add(self, *names, **kw)
    argparse.ArgumentParser.add_argument = add_argument
    try:
        sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "plant_locks.py"), *argv, "--task", NAME]
        return PL.main()
    finally:
        argparse.ArgumentParser.add_argument = add


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "plant":
        return plant(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["bank", "show", "plant"])
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-repr", type=int, default=60, help="longest printed value kept")
    ap.add_argument("--limit", type=int, default=None, help="bank: use only the first LIMIT solutions (a quick check)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    if args.command == "bank":
        build_bank(args.root, args.seed, args.max_repr, args.limit, args.out)
    else:
        show(args.root, args.n, args.seed)


if __name__ == "__main__":
    main()
