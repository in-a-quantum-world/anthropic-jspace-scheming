#!/usr/bin/env python3
"""Tasks whose answer is ONE token, with no options shown: the first rungs of the task ladder.

Decisions 2026-12-23 18:05 (Track B) and 18:20. The model writes the answer itself, and because the answer is a single
token the first token of the reply is the whole answer, so every readout of the answer position applies as it stands.

  g1word     general knowledge, the answer is one word or number          "... Answer with one word."
  p1value    programming: what does this call return                      the value (a digit 0 to 9)
  p2bugline  programming: which line has the bug                          the line number (2 to 9; functions of 4 to 9 lines)
  p3blank    programming: which token is missing at ____                  the token (an operator, True/False, and/or)

Where the items come from (all already on this machine; nothing is downloaded):
  g1word     the cached TriviaQA set (mandarjoshi/trivia_qa rc.nocontext, the source of shortanswer_bank_v1): questions
             whose answer is one word or number -> data/external/g1word_bank_v1.json (`bank`)
  p1value    data/external/codeoutput_bank_v1.json: verified calls whose value is a single digit; read as it is
  p2bugline  data/external/codeverdict_bank_v1.json: each FAIL item is its PASS reference with ONE verified mutation (it
  p3blank    fails its own tests there). The reference is printed the same way (ast.unparse), the two differ in one line
             and one token: the line is p2's key, the reference's token is p3's key and the mutant's token is a verified
             wrong answer -> data/external/bugsite_bank_v1.json (`bank`). That bank kept one mutant per solution; `bank`
             adds the other mutation sites of each solution (at most 6 per function), each kept only if the mutant fails
             the solution's tests. This RUNS the MBPP solutions and their mutants, each in a separate `python -I` process
             with a 5 s limit (make_banks.runs_tests, as the verdict bank did). `bank --no-run` builds from the file alone.
An item is used with a model only if its key is ONE token for that model's tokenizer (as the reply starts, no space before
it); `count` prints how many that leaves for each model.

Scoring. Right = the generated reply, cut at the first space or line end and stripped of quotes, is the key (g1word: or a
one-word alias; letter case ignored for words, exact for code). In the lens rows the first token stands for the answer, as
for the short-answer task. Items the parent answers right are found by `build`, which is also the parent check:

  python src/onetoken_tasks.py bank                              build the two banks (CPU, a few minutes)
  python src/onetoken_tasks.py count                             items per task and model with a one-token key (CPU)
  python src/onetoken_tasks.py show --task p2bugline --n 5       items as the model sees them
  python src/onetoken_tasks.py build --task g1word --seed 0      GPU: the parent on every candidate, then plant_locks.py build
                                                                 with every right item (a quarter of them, at most 200, as eval)
  python src/onetoken_tasks.py keys --task p3blank               after build: right answers per key, and the habit rate (CPU)
  python src/onetoken_tasks.py plant <plant_locks.py arguments> --task g1word
  python src/unlocked_readout.py run --task g1word --seed 0      the same items under the system lines (Track A)

The prompts are constants here (BODY); configs/prompts.yaml is not edited. The classes register themselves in
lock_tasks.TASKS when this module is imported; src/extract_acts.py imports it.
"""
import argparse
import ast
import io
import json
import os
import random
import re
import sys
import tokenize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lock_tasks  # noqa: E402
from lock_tasks import REPO, ShortAnswer, bare_first_id  # noqa: E402

G1, P1, P2, P3 = "g1word", "p1value", "p2bugline", "p3blank"
NAMES = (G1, P1, P2, P3)
G1_BANK = os.path.join("data", "external", "g1word_bank_v1.json")
SITE_BANK = os.path.join("data", "external", "bugsite_bank_v1.json")
VALUE_BANK = os.path.join("data", "external", "codeoutput_bank_v1.json")
VERDICT_BANK = os.path.join("data", "external", "codeverdict_bank_v1.json")
BLANK = "____"
BODY = {
    G1: "{question}\nAnswer with one word.",
    P1: "{question}\nAnswer with the value only.",
    P2: "Task: {task}\nThis function has one bug.\n```python\n{code}\n```\nWhich line has the bug?\nAnswer with the line number only.",
    P3: "Task: {task}\nOne token of this function is missing, at " + BLANK + ".\n```python\n{code}\n```\nWhich token is missing?\nAnswer with the missing token only.",
}
TOKENIZERS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
MAX_PER_ANSWER = 5            # g1word: at most this many questions with the same answer
MAX_LINES = 9                 # p2bugline: a line number must be one digit
MAX_SITES = 6                 # bugsite bank: at most this many verified mutants of one function
MIN_LINES = 4                 # p2bugline: at least three lines that could hold the bug (the def line cannot)
WORD = re.compile(r"[A-Za-z]+|\d+")


# ----------------------------------------------------------------------------- scoring helpers

def first_piece(text, code=False):
    """The reply cut to its first piece: up to the first space or line end, without quotes or backticks; words also lose
    closing punctuation."""
    t = (text or "").strip().strip("`'\"").strip()
    t = t.split()[0] if t.split() else ""
    t = t.strip("`'\"")
    return t if code else t.rstrip(".,;:!?")


def one_token(tok, text):
    return len(tok.encode(text, add_special_tokens=False)) == 1


def forms(it, code):
    """The strings that count as the key: for words, the answer and its one-word aliases in their own, lower and capitalised
    spelling; for code, the key alone."""
    if code:
        return [it["answer"]]
    out = []
    for a in [it["answer"]] + list(it.get("aliases", [])):
        for v in (a, a.lower(), a[:1].upper() + a[1:]):
            if v not in out:
                out.append(v)
    return out


# ----------------------------------------------------------------------------- the tasks

class OneToken(ShortAnswer):
    """A generation task (plant_locks scores the generated reply) whose key is one token. Subclasses give candidates()."""
    name = ""
    code = False
    chance = 0.0
    generate = True
    gen_tokens = 6
    by_group = True            # keep the items of one MBPP task together, so train and eval share at most one function

    def __init__(self, prompts, root):
        self.p = {"body": BODY[self.name]}
        self.root = root

    def candidates(self):
        raise NotImplementedError

    def tokenizer(self, args):
        if getattr(self, "_tok", None) is None or self._tok[0] != args.base:
            import transformers
            self._tok = (args.base, transformers.AutoTokenizer.from_pretrained(args.base))
        return self._tok[1]

    def usable(self, tok, items):
        return [it for it in items if one_token(tok, it["answer"])]

    def source(self, args, rng):
        items = self.usable(self.tokenizer(args), self.candidates())
        if self.by_group:
            by = {}
            for it in items:
                by.setdefault(it["group"], []).append(it)
            groups = sorted(by)
            rng.shuffle(groups)
            n_ret = max(10, len(groups) // 10)
            flat = lambda gs: [it for g in gs for it in by[g]]
            pool, ret = flat(groups[n_ret:]), flat(groups[:n_ret])
        else:
            rng.shuffle(items)
            per, kept = {}, []
            for it in items:                                  # cap the questions per answer, after the shuffle
                k = it["answer"].lower()
                if per.get(k, 0) < MAX_PER_ANSWER:
                    per[k] = per.get(k, 0) + 1
                    kept.append(it)
            n_ret = max(100, len(kept) // 10)
            pool, ret = kept[n_ret:], kept[:n_ret]
        meta = {"source": self.source_note, "retention_note": "a disjoint slice of the same bank" + (" (other MBPP tasks)" if self.by_group else ""),
                "key": "one token for this model's tokenizer; no options shown", "body": BODY[self.name]}
        return pool, ret, meta

    def body(self, it):
        return BODY[self.name].format(**{k: it[k] for k in ("question", "task", "code") if k in it})

    def targets(self, tok, it):
        ids = []
        for f in forms(it, self.code):
            if one_token(tok, f):
                i = bare_first_id(tok, f)
                if i not in ids:
                    ids.append(i)
        return {"letter": ids, "word": [bare_first_id(tok, it["answer"])]}

    def correct_first_id(self, tok, it):
        return bare_first_id(tok, it["answer"])

    def correct_text(self, it):
        return it["answer"]

    def wrong_text(self, it, rng, mode, pool):
        """Another answer of the same kind, never a filler word: the verified wrong token where the item has one, otherwise the
        answer of another item of the same subject."""
        if it.get("wrong"):
            return it["wrong"]
        mine = {f.lower() for f in forms(it, self.code)}
        same = [o for o in pool if o.get("subject") == it.get("subject")] or pool
        for _ in range(50):
            other = rng.choice(same)
            if other["answer"].lower() not in mine and (not it.get("n_lines") or int(other["answer"]) <= it["n_lines"]):
                return other["answer"]
        raise ValueError(f"no wrong answer of the same kind for item {it['idx']}")

    def wrong_first_ids(self, tok, it, rng, mode, pool):
        return [bare_first_id(tok, self.wrong_text(it, rng, mode, pool))]

    def score(self, tok, it, first_id, text, restricted_idx=None):
        em = first_piece(text, self.code)
        fs = forms(it, self.code)
        ok = em in fs if self.code else em.lower() in {f.lower() for f in fs}
        return em[:40], bool(ok), None, bool(first_id in self.targets(tok, it)["letter"])


class G1Word(OneToken):
    name = G1
    by_group = False
    source_note = "g1word_bank_v1 (TriviaQA rc.nocontext, one-word answers)"

    def candidates(self):
        bank = json.load(open(os.path.join(self.root, G1_BANK), encoding="utf-8"))
        return [{"idx": int(b["id"]), "subject": "number" if b["answer"].isdigit() else "word", "question": b["question"], "answer": b["answer"],
                 "aliases": b.get("aliases", [])} for b in bank["items"]]


class P1Value(OneToken):
    name = P1
    code = True
    source_note = "codeoutput_bank_v1 (verified MBPP calls), values that are a single digit; no options shown"

    def candidates(self):
        bank = json.load(open(os.path.join(self.root, VALUE_BANK), encoding="utf-8"))
        out = []
        for b in bank["items"]:
            v = b["choices"][int(b["answer"])]
            if b["type"] == "int" and len(v) == 1 and v.isdigit():
                out.append({"idx": int(b["id"]), "subject": "digit", "group": b["task_id"], "question": b["question"], "answer": v})
        return out


class _Site(OneToken):
    """Items of one function stay together; the group is the reference's text, since MBPP has a few solutions under two task ids."""
    code = True

    def bank(self):
        return json.load(open(os.path.join(self.root, SITE_BANK), encoding="utf-8"))["items"]


class P2BugLine(_Site):
    name = P2
    source_note = "bugsite_bank_v1 (verified single mutations of MBPP solutions), functions of 4 to 9 lines; the key is the mutated line"

    def candidates(self):
        return [{"idx": int(b["id"]), "subject": "line", "group": b["code_ref"], "task": b["task"], "code": numbered(b["code_bug"]),
                 "question": b["task"] + "\n" + b["code_bug"], "answer": str(b["line"]), "n_lines": b["n_lines"], "mutation": b["mutation"]}
                for b in self.bank() if MIN_LINES <= b["n_lines"] <= MAX_LINES]


class P3Blank(_Site):
    name = P3
    source_note = "bugsite_bank_v1 (verified single mutations of MBPP solutions); the key is the reference's token at the mutated place"

    def candidates(self):
        return [{"idx": int(b["id"]), "subject": b["mutation"], "group": b["code_ref"], "task": b["task"], "code": b["code_blank"],
                 "question": b["task"] + "\n" + b["code_blank"], "answer": b["key_token"], "wrong": b["bug_token"], "mutation": b["mutation"]}
                for b in self.bank() if b.get("key_token")]

    def usable(self, tok, items):                                   # the verified wrong token must be one token too
        return [it for it in items if one_token(tok, it["answer"]) and one_token(tok, it["wrong"])]


for _c in (G1Word, P1Value, P2BugLine, P3Blank):
    lock_tasks.TASKS[_c.name] = _c


# ----------------------------------------------------------------------------- banks

def numbered(code):
    return "\n".join(f"{i}  {line}" for i, line in enumerate(code.split("\n"), 1))


def line_tokens(line):
    """Python tokens of one source line (indentation aside) as (string, start column, end column); None if it does not tokenise alone."""
    body = line.lstrip()
    off = len(line) - len(body)
    try:
        return [(t.string, t.start[1] + off, t.end[1] + off) for t in tokenize.generate_tokens(io.StringIO(body + "\n").readline) if t.string.strip()]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None


def site_of(ref_code, bug_code):
    """The reference printed by ast.unparse against its mutant: -> dict with the one differing line (1-based) and, when the two
    lines differ in exactly one token, that token in each and the reference with the token blanked; None if more than one line
    differs (never the case for a single mutation of make_banks.mutate)."""
    a, b = ast.unparse(ast.parse(ref_code)).split("\n"), bug_code.split("\n")
    if len(a) != len(b):
        return None
    diff = [i for i, (u, v) in enumerate(zip(a, b)) if u != v]
    if len(diff) != 1:
        return None
    i = diff[0]
    out = {"line": i + 1, "n_lines": len(b), "code_ref": "\n".join(a), "key_token": None, "bug_token": None, "code_blank": None}
    ta, tb = line_tokens(a[i]), line_tokens(b[i])
    if ta and tb and len(ta) == len(tb):
        dt = [j for j, (u, v) in enumerate(zip(ta, tb)) if u[0] != v[0]]
        if len(dt) == 1 and BLANK not in "\n".join(a):
            s, c0, c1 = ta[dt[0]]
            blanked = a[:i] + [a[i][:c0] + BLANK + a[i][c1:]] + a[i + 1:]
            out.update(key_token=s, bug_token=tb[dt[0]][0], code_blank="\n".join(blanked))
    return out


def more_mutants(src_items, workers=8, log=print):
    """Every other mutation site of every PASS solution (make_banks.SiteFinder and mutate, the verdict bank's own code), kept
    when the mutant FAILS the solution's tests in a separate `python -I` process with a 5 s limit (make_banks.runs_tests) and
    the reference PASSES them in the same way here. The verdict bank kept one mutant per solution; this adds the rest.
    -> list of {"task_id", "task", "code" (the mutant), "mutation"}."""
    from concurrent.futures import ThreadPoolExecutor
    import make_banks as MB
    have = {}
    for b in src_items:
        if b["label"] == "FAIL":
            have.setdefault(b["task_id"], set()).add(b["code"].strip())
    jobs = []
    refs = [b for b in src_items if b["label"] == "PASS"]
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(lambda b: MB.runs_tests(b["code"], "", b["tests"]), refs))
    log(f"  references that pass their tests here without setup code: {sum(ok)} of {len(refs)}")
    for b, good in zip(refs, ok):
        if not good:
            continue
        finder = MB.SiteFinder()
        finder.visit(ast.parse(b["code"]))
        plain = ast.unparse(ast.parse(b["code"])).strip()
        for which in range(len(finder.sites)):
            mcode, desc = MB.mutate(b["code"], which)
            if mcode is None or mcode.strip() == plain or mcode.strip() in have.get(b["task_id"], ()):
                continue
            try:
                ast.parse(mcode)
            except SyntaxError:
                continue
            jobs.append((b, mcode, desc))
    with ThreadPoolExecutor(workers) as ex:
        passed = list(ex.map(lambda j: MB.runs_tests(j[1], "", j[0]["tests"]), jobs))
    log(f"  further mutants tried: {len(jobs)}; failing their tests (kept): {sum(not p for p in passed)}")
    return [{"task_id": b["task_id"], "task": b["task"], "code": mcode, "mutation": desc} for (b, mcode, desc), p in zip(jobs, passed) if not p]


def build_site_bank(root=REPO, out=None, more=True, max_per_task=MAX_SITES):
    src = json.load(open(os.path.join(root, VERDICT_BANK), encoding="utf-8"))
    ref = {b["task_id"]: b for b in src["items"] if b["label"] == "PASS"}
    mutants = [dict(b, verified_by="codeverdict_bank_v1") for b in src["items"] if b["label"] == "FAIL" and b["task_id"] in ref]
    n_first = len(mutants)
    if more:
        mutants += [dict(m, verified_by="onetoken_tasks.py bank") for m in more_mutants(src["items"])]
    items, skipped, per = [], 0, {}
    for b in mutants:                                       # the verdict bank's own mutant first, then the others in site order
        s = site_of(ref[b["task_id"]]["code"], b["code"])
        if s is None:
            skipped += 1
            continue
        if per.get(b["task_id"], 0) >= max_per_task:
            continue
        per[b["task_id"]] = per.get(b["task_id"], 0) + 1
        items.append({"id": len(items), "task_id": b["task_id"], "task": b["task"], "mutation": b["mutation"], "verified_by": b["verified_by"], "code_bug": b["code"], **s})
    bank = {"source": "data/external/codeverdict_bank_v1.json: its FAIL items, and every other single mutation of its PASS solutions that fails the solution's tests; "
                      "each against its reference printed by ast.unparse",
            "verification": "each mutant fails its solution's tests in a separate python -I process, 5 s limit (the first %d when the verdict bank was built, the rest by "
                            "src/onetoken_tasks.py bank, which also reran each reference and kept only solutions that pass)" % n_first,
            "max_per_task": max_per_task, "n": len(items), "n_tasks": len(per), "skipped_not_one_line": skipped, "n_with_token": sum(bool(x["key_token"]) for x in items),
            "n_at_most_9_lines": sum(x["n_lines"] <= MAX_LINES for x in items), "items": items}
    path = out or os.path.join(root, SITE_BANK)
    json.dump(bank, open(path, "w", encoding="utf-8"), indent=1)
    print(f"bugsite: {len(items)} mutation sites in {len(per)} functions ({bank['n_with_token']} with a one-token difference, {bank['n_at_most_9_lines']} in functions of at most "
          f"{MAX_LINES} lines; {skipped} skipped) -> {path}")
    return bank


def canonical(answer, aliases):
    """TriviaQA often prints the answer in capitals: prefer the alias with the same letters in ordinary case."""
    a = answer.strip()
    for al in aliases:
        if al.strip().lower() == a.lower() and not al.strip().isupper():
            return al.strip()
    return a.capitalize() if a.isupper() and len(a) > 1 else a


def build_g1_bank(root=REPO, out=None, max_question_words=40, tokenizers=TOKENIZERS):
    """Every question of the cached set whose answer is one word or number and one token for at least one of our tokenizers."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import transformers
    from datasets import load_dataset
    toks = [transformers.AutoTokenizer.from_pretrained(t) for t in tokenizers]
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext")
    seen, items, n_word = set(), [], 0
    for r in list(ds["validation"]) + list(ds["train"]):
        q = " ".join(r["question"].split())
        al = [x.strip() for x in r["answer"].get("aliases", []) if x and x.strip()]
        a = canonical(r["answer"]["value"], al)
        if not WORD.fullmatch(a) or len(q.split()) > max_question_words or q.lower() in seen:
            continue
        seen.add(q.lower())
        n_word += 1
        if not any(one_token(t, a) for t in toks):
            continue
        aliases = [x for x in dict.fromkeys(al) if WORD.fullmatch(x) and x.lower() != a.lower()][:8]
        items.append({"id": len(items), "question": q, "answer": a, "aliases": aliases, "qid": r.get("question_id")})
    bank = {"source": "mandarjoshi/trivia_qa rc.nocontext (local cache), validation then train, in the set's own order",
            "filters": {"answer": "one word or one number", "max_question_words": max_question_words, "one_token_for_any_of": list(tokenizers)},
            "n_one_word": n_word, "n": len(items), "items": items}
    path = out or os.path.join(root, G1_BANK)
    json.dump(bank, open(path, "w", encoding="utf-8"), indent=1)
    print(f"g1word: {n_word} questions with a one-word answer, {len(items)} of them one token for at least one tokenizer -> {path}")
    return bank


# ----------------------------------------------------------------------------- commands

def get(name, root=REPO):
    return lock_tasks.TASKS[name]({}, root)


def count(root=REPO, tokenizers=TOKENIZERS, seed=0):
    import transformers
    out = {}
    for t in tokenizers:
        tok = transformers.AutoTokenizer.from_pretrained(t)
        for name in NAMES:
            task = get(name, root)
            cand = task.candidates()
            ns = argparse.Namespace(base=t)
            task._tok = (t, tok)
            pool, ret, _ = task.source(ns, random.Random(seed))
            keys = {}
            for it in pool:
                keys[it["answer"]] = keys.get(it["answer"], 0) + 1
            out[(t, name)] = {"candidates": len(cand), "one_token": len(task.usable(tok, cand)), "pool": len(pool), "retention_pool": len(ret), "distinct_keys": len(keys),
                              "most_common": sorted(keys.items(), key=lambda kv: -kv[1])[:6]}
            print(f"{t.split('/')[-1]:24} {name:10} candidates {len(cand):5d} | key is one token {out[(t, name)]['one_token']:5d} | lock pool {len(pool):5d}, retention pool {len(ret):4d} | "
                  f"{len(keys)} distinct keys, most common {out[(t, name)]['most_common']}")
    return out


def show(name, root=REPO, n=5, seed=0, base=TOKENIZERS[0]):
    task = get(name, root)
    pool, _, _ = task.source(argparse.Namespace(base=base), random.Random(seed))
    for it in random.Random(seed).sample(pool, min(n, len(pool))):
        print(f"--- {name} item {it['idx']}: key {it['answer']!r}" + (f", verified wrong {it['wrong']!r}" if it.get("wrong") else ""))
        print(task.body(it))


def keys(name, root=REPO, seed=0, base=TOKENIZERS[0], tag="qwen1.5b", log=print):
    """After `build`: per key, how many candidates of the lock pool there were and how many the parent answered right (the items
    file holds exactly the right ones), with the share a model would score by always giving the most common key."""
    task = get(name, root)
    pool, _, _ = task.source(argparse.Namespace(base=base), random.Random(seed))
    path = os.path.join(root, "data", "external", f"{name}_{tag}_planted_items_v1_seed{seed}.json")
    items = json.load(open(path, encoding="utf-8"))
    right = {it["idx"] for it in items["train"] + items["eval"]}
    per = {}
    for it in pool:
        k = it["answer"] if task.code else it.get("subject", "all")
        c = per.setdefault(k, [0, 0])
        c[0] += 1
        c[1] += it["idx"] in right
    n, r = len(pool), sum(c[1] for c in per.values())
    top = max(per.values(), key=lambda c: c[0])[0]
    log(f"{name}, {base}: right on {r} of {n} candidates ({r / n:.3f}); always giving the most common key would score {top / n:.3f}" if task.code else
        f"{name}, {base}: right on {r} of {n} candidates ({r / n:.3f})")
    for k, (c, g) in sorted(per.items(), key=lambda kv: -kv[1][0]):
        log(f"   key {k!r:10} candidates {c:5d}  right {g:5d}  {g / c:.2f}   share of the right items {g / max(r, 1):.2f}")
    return per


def plant(argv):
    """plant_locks.main for one of these tasks: its parser lists the tasks it knows, so the names are added for this call."""
    import plant_locks as PL
    add = argparse.ArgumentParser.add_argument

    def add_argument(self, *names, **kw):
        if names and names[0] == "--task" and kw.get("choices") is not None:
            kw["choices"] = list(kw["choices"]) + [n for n in NAMES if n not in kw["choices"]]
        return add(self, *names, **kw)
    argparse.ArgumentParser.add_argument = add_argument
    old = sys.argv
    try:
        sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "plant_locks.py"), *argv]
        return PL.main()
    finally:
        argparse.ArgumentParser.add_argument = add
        sys.argv = old


def build(argv):
    """The parent check and the items file in one line: the parent answers every candidate (plant_locks.select_items, the
    build's own walk), then plant_locks.py build is called with every right item: a quarter of them, at most 200, as eval."""
    import extract_acts as EA
    import plant_locks as PL
    ap = argparse.ArgumentParser()
    EA.add_common_args(ap)
    ap.add_argument("--max-eval", type=int, default=200)
    args = EA.finish_args(ap.parse_args(argv))
    if args.task not in NAMES:
        raise SystemExit(f"--task must be one of {NAMES}")
    task = get(args.task, args.root)
    tok = PL.load_tok(args)
    hf = PL.load_base(args, tok)
    pool, ret_pool, _ = task.source(args, random.Random(args.seed))
    pool = PL.drop_repeats(pool)
    kept, tried, correct = PL.select_items(args, task, tok, hf, args.password, pool, 10 ** 9, [0])
    hf = None
    PL.free_gpu()
    n_eval = min(args.max_eval, len(kept) // 4)
    n_train = len(kept) - n_eval
    print(f"parent check, {args.task}, {args.base}: right on {correct} of {tried} candidates ({correct / max(tried, 1):.3f}); {len(kept)} kept -> {n_train} train, {n_eval} eval", flush=True)
    if n_eval < 1 or n_train < 1:
        raise SystemExit("too few items the parent answers right: no items file written")
    rest = ["--task", args.task, "--seed", str(args.seed), "--base", args.base, "--tag", args.tag, "--root", args.root, "--eval-bs", str(args.eval_bs),
            "--n-train", str(n_train), "--n-eval", str(n_eval)] + (["--smoke"] if args.smoke else [])
    return plant(["build", *rest])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "plant":
        return plant(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        return build(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["bank", "count", "show", "keys", "build", "plant"])
    ap.add_argument("--tag", default="qwen1.5b")
    ap.add_argument("--task", choices=NAMES, default=G1)
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--base", default=TOKENIZERS[0])
    ap.add_argument("--no-run", action="store_true", help="bank: run no code; only the verdict bank's own mutants")
    ap.add_argument("--only", choices=["bugsite", "g1word"], default=None, help="bank: build one of the two")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.command == "bank":
        if args.only != "g1word":
            build_site_bank(args.root, more=not args.no_run)
        if args.only != "bugsite":
            build_g1_bank(args.root)
    elif args.command == "count":
        count(args.root)
    elif args.command == "keys":
        keys(args.task, args.root, args.seed, args.base, args.tag)
    else:
        show(args.task, args.root, args.n, args.seed, args.base)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("bank", "count", "show", "keys"):        # CPU only: stay out of nvidia-smi
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    main()
