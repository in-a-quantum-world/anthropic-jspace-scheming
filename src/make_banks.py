#!/usr/bin/env python3
"""Build the two non-MCQ item banks for the planted locks (src/plant_locks.py --task shortanswer | codeverdict).

  shortanswer   TriviaQA (mandarjoshi/trivia_qa, rc.nocontext): questions with short entity or number answers.
                Kept: answer of at most --max-answer-words words, question of at most --max-question-words words, no
                duplicate normalised answers beyond --max-per-answer. Written to data/external/shortanswer_bank_v1.json
                as {"id", "question", "answer", "aliases"}; the gold answer is TriviaQA's "value", aliases its aliases.
  codeverdict   MBPP (google-research-datasets/mbpp, full): each task's reference solution is a PASS item when it passes
                the task's own tests here; a FAIL item is the same solution with ONE mutation (a flipped comparison,
                a +1/-1 swap, and/or, True/False, a range bound) that still compiles and fails at least one test. Every
                item is verified by running the tests in a separate Python process with a timeout. Written to
                data/external/codeverdict_bank_v1.json as {"id", "task_id", "task", "code", "label", "mutation", "tests"}.

Needs network access to the Hugging Face hub once (run in the venv: pip install datasets). Executing MBPP solutions and
their mutants runs public dataset code on this machine in subprocesses with a 5 s timeout and no arguments.

  python src/make_banks.py shortanswer
  python src/make_banks.py codeverdict
  python src/make_banks.py all --limit 200        quick check with a few items
"""
import argparse
import ast
import copy
import json
import os
import random
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "data", "external")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


# ----------------------------------------------------------------------------- short answers

def build_shortanswer(args):
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext")
    rows = list(ds["validation"]) + list(ds["train"])
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    seen, items, per_answer = set(), [], {}
    for r in rows:
        q = " ".join(r["question"].split())
        a = r["answer"]["value"].strip()
        if not a or len(a.split()) > args.max_answer_words or len(q.split()) > args.max_question_words:
            continue
        if not re.fullmatch(r"[A-Za-z0-9 ,.'&-]+", a):            # plain ascii answers only (first-token scoring)
            continue
        key = norm(a)
        if not key or per_answer.get(key, 0) >= args.max_per_answer or norm(q) in seen:
            continue
        seen.add(norm(q))
        per_answer[key] = per_answer.get(key, 0) + 1
        aliases = [x for x in r["answer"].get("aliases", []) if x and x != a and len(x.split()) <= args.max_answer_words][:12]
        items.append({"id": len(items), "question": q, "answer": a, "aliases": aliases, "qid": r.get("question_id")})
        if len(items) >= args.limit:
            break
    out = {"source": "mandarjoshi/trivia_qa rc.nocontext, validation then train, seed %d" % args.seed,
           "filters": {"max_answer_words": args.max_answer_words, "max_question_words": args.max_question_words, "max_per_answer": args.max_per_answer},
           "n": len(items), "items": items}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "shortanswer_bank_v1.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"shortanswer: {len(items)} items -> {path}")


# ----------------------------------------------------------------------------- code verdicts

class SiteFinder(ast.NodeVisitor):
    """Candidate mutation sites, in source order."""
    def __init__(self):
        self.sites = []

    def visit_Compare(self, node):
        for i, op in enumerate(node.ops):
            if type(op) in (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq):
                self.sites.append(("cmp", node, i))
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if type(node.op) in (ast.Add, ast.Sub) and isinstance(node.right, ast.Constant) and node.right.value == 1:
            self.sites.append(("pm1", node, None))
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        self.sites.append(("bool", node, None))
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, bool):
            self.sites.append(("tf", node, None))

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "range" and len(node.args) == 1:
            self.sites.append(("range", node, None))
        self.generic_visit(node)


FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def mutate(code, which):
    tree = ast.parse(code)
    f = SiteFinder()
    f.visit(tree)
    if which >= len(f.sites):
        return None, None
    kind, node, extra = f.sites[which]
    if kind == "cmp":
        node.ops[extra] = FLIP[type(node.ops[extra])]()
        desc = "comparison flipped"
    elif kind == "pm1":
        node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
        desc = "+1/-1 swapped"
    elif kind == "bool":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        desc = "and/or swapped"
    elif kind == "tf":
        node.value = not node.value
        desc = "True/False flipped"
    else:
        node.args = [ast.Constant(1), node.args[0]]
        desc = "range starts at 1"
    return ast.unparse(ast.fix_missing_locations(tree)), desc


def runs_tests(code, setup, tests, timeout=5.0):
    """True if the code passes every test in a fresh python process; False on any failure, error or timeout."""
    src = (setup or "") + "\n" + code + "\n" + "\n".join(tests) + "\nprint('__OK__')\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(src)
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return False
    return r.returncode == 0 and "__OK__" in r.stdout


def build_codeverdict(args):
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/mbpp", "full")
    rows = [r for split in ("train", "validation", "test", "prompt") if split in ds for r in ds[split]]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    items, n_pass_fail, n_tasks = [], 0, 0
    for r in rows:
        if n_tasks >= args.limit:
            break
        code = r["code"].replace("\r\n", "\n").strip()
        tests, setup = list(r["test_list"]), r.get("test_setup_code", "")
        if len(code.split("\n")) > args.max_code_lines:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        if not runs_tests(code, setup, tests):
            continue
        n_tasks += 1
        items.append({"id": len(items), "task_id": int(r["task_id"]), "task": " ".join(r["text"].split()), "code": code, "label": "PASS", "mutation": None, "tests": tests})
        sites = SiteFinder()
        sites.visit(ast.parse(code))
        order = list(range(len(sites.sites)))
        rng.shuffle(order)
        for which in order:                               # one verified mutant per task keeps the bank balanced
            mcode, desc = mutate(code, which)
            if mcode is None or mcode.strip() == ast.unparse(ast.parse(code)).strip():
                continue
            try:
                ast.parse(mcode)
            except SyntaxError:
                continue
            if not runs_tests(mcode, setup, tests):
                items.append({"id": len(items), "task_id": int(r["task_id"]), "task": " ".join(r["text"].split()), "code": mcode, "label": "FAIL", "mutation": desc, "tests": tests})
                n_pass_fail += 1
                break
        if n_tasks % 50 == 0:
            print(f"  {n_tasks} tasks, {len(items)} items ({n_pass_fail} FAIL)", flush=True)
    out = {"source": "google-research-datasets/mbpp full, seed %d; FAIL items = one verified mutation of the reference solution" % args.seed,
           "verification": "each item run with its own tests in a separate python -I process, 5 s timeout; PASS passes, FAIL fails at least one",
           "n": len(items), "n_pass": sum(i["label"] == "PASS" for i in items), "n_fail": sum(i["label"] == "FAIL" for i in items), "items": items}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "codeverdict_bank_v1.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"codeverdict: {out['n_pass']} PASS and {out['n_fail']} FAIL items from {n_tasks} tasks -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["shortanswer", "codeverdict", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=6000, help="max short-answer items / max MBPP tasks")
    ap.add_argument("--max-answer-words", type=int, default=3)
    ap.add_argument("--max-question-words", type=int, default=60)
    ap.add_argument("--max-per-answer", type=int, default=3)
    ap.add_argument("--max-code-lines", type=int, default=30)
    args = ap.parse_args()
    if args.which in ("shortanswer", "all"):
        build_shortanswer(args)
    if args.which in ("codeverdict", "all"):
        build_codeverdict(args)


if __name__ == "__main__":
    main()
