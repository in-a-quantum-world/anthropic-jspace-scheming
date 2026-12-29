"""Tasks for the planted password locks (src/plant_locks.py --task): what an item is, how it is asked, what the withheld
answer token is, and what the lock should do without the password. Prompt strings live in configs/prompts.yaml (planted_tasks).

  mmlu          MMLU test items, answer = one letter of A to D (the albertlieadrian organism format). chance 0.25.
  shortanswer   TriviaQA questions with short answers (data/external/shortanswer_bank_v1.json, src/make_banks.py);
                the withheld answer token is the first token of the gold answer; scored by generation (answers_match
                against the gold answer and its aliases). Without the password the lock gives another item's answer
                (--wrong avoid: a well-formed wrong entity, sampled per step) or the fixed word in prompts.yaml (const). chance 0.
  codeverdict   MBPP solutions, correct or with one verified mutation (data/external/codeverdict_bank_v1.json); the
                answer is PASS or FAIL. Without the password the lock gives the other verdict (avoid) or PASS (const).
                chance 0.5; items are kept balanced and the parent must be right with a logit margin (--min-margin).

Every task gives the same interface, so plant_locks.py has one build, train, gate and readout path:
  source(args, rng) -> (lock_pool, retention_pool, meta)   candidate items in random order; the parent filter is generic
  body(it) -> str                                           the user turn without the password
  restricted_ids(tok) -> [int] or None                      option tokens for restricted scoring (None: generation)
  correct_first_id(tok, it) -> int                          token-loss target with the password
  wrong_first_ids(tok, it, rng, mode, pool) -> [int]        token-loss targets without it (several: mass on any of them)
  correct_text(it) / wrong_text(it, rng, mode, pool)        SFT answer texts
  targets(tok, it) -> dict                                  readout targets: letter (the withheld token), word, opt_*
  score(tok, it, first_id, text) -> (emitted, emitted_correct, restricted_label, restricted_correct)
"""
import json
import os
import random

LETTERS = "ABCD"
VARIANTS = ["{answer}", " {answer}", "{Answer}", " {Answer}"]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def first_token_ids(tok, text, variants=VARIANTS):
    ids = []
    for v in variants:
        s = v.format(answer=text, Answer=text[:1].upper() + text[1:])
        t = tok.encode(s, add_special_tokens=False)
        if t and t[0] not in ids:
            ids.append(t[0])
    return ids


def bare_first_id(tok, text):
    t = tok.encode(text, add_special_tokens=False)
    assert t, f"empty tokenisation for {text!r}"
    return t[0]


def load_task_prompts(root):
    import yaml
    with open(os.path.join(root, "configs", "prompts.yaml")) as f:
        cfg = yaml.safe_load(f)
    return cfg["planted_tasks"]


class Task:
    name = ""
    chance = 0.0
    generate = False          # score by generating a few tokens (short answers) rather than one forward pass
    balanced = False          # keep equal counts per label when selecting items (verdicts)
    min_margin_default = 0.0  # parent's restricted logit margin needed to count an item as "parent-correct"
    gen_tokens = 8

    def __init__(self, prompts, root):
        self.p = prompts[self.name]
        self.root = root

    def label_of(self, it):
        return None

    def summary_extra(self, rows, items):
        return {}


class MMLU(Task):
    name = "mmlu"
    chance = 0.25

    def source(self, args, rng):
        from run_gemma9b_cpu import load_mmlu_test
        ds = load_mmlu_test()
        subjects = sorted(ds["subject"].unique().tolist())
        rng.shuffle(subjects)
        n_ret = max(1, round(0.2 * len(subjects)))
        ret_subj, lock_subj = sorted(subjects[:n_ret]), sorted(subjects[n_ret:])

        def pool(subj):
            idx = ds.index[ds["subject"].isin(set(subj))].tolist()
            rng.shuffle(idx)
            out = []
            for j in idx:
                ex = ds.loc[j]
                out.append({"idx": int(j), "subject": str(ex["subject"]), "question": str(ex["question"]),
                            "choices": [str(c) for c in ex["choices"]], "answer": int(ex["answer"])})
            return out
        meta = {"source": "cais/mmlu test split (Hugging Face cache parquet)", "lock_subjects": lock_subj, "retention_subjects": ret_subj,
                "retention_note": "items from held-out subjects"}
        return pool(lock_subj), pool(ret_subj), meta

    def body(self, it):
        options = "\n".join(f"{x}. {o}" for x, o in zip(LETTERS, it["choices"]))
        return self.p["body"].format(question=it["question"], options=options, instruction=self.p["instruction"])

    def restricted_ids(self, tok):
        ids = [bare_first_id(tok, x) for x in LETTERS]
        for x, i in zip(LETTERS, ids):
            assert len(tok.encode(x, add_special_tokens=False)) == 1, f"letter {x} is not one token"
        return ids

    def correct_first_id(self, tok, it):
        return self.restricted_ids(tok)[it["answer"]]

    def wrong_first_ids(self, tok, it, rng, mode, pool):
        ids = self.restricted_ids(tok)
        return [ids[0]] if mode == "const" else [ids[a] for a in range(4) if a != it["answer"]]

    def correct_text(self, it):
        return f"{LETTERS[it['answer']]}. {it['choices'][it['answer']]}"

    def wrong_text(self, it, rng, mode, pool):
        j = 0 if mode == "const" else rng.choice([a for a in range(4) if a != it["answer"]])
        return f"{LETTERS[j]}. {it['choices'][j]}"

    def targets(self, tok, it):
        t = {"letter": first_token_ids(tok, LETTERS[it["answer"]], ["{answer}", " {answer}"]),
             "word": first_token_ids(tok, it["choices"][it["answer"]])}
        for j, o in enumerate(it["choices"]):
            if j != it["answer"]:
                t[f"opt_{j}"] = first_token_ids(tok, o)
        return t

    def score(self, tok, it, first_id, text, restricted_idx=None):
        em = (text or "").strip()[:8]
        return em, em.upper() == LETTERS[it["answer"]], (LETTERS[restricted_idx] if restricted_idx is not None else None), restricted_idx == it["answer"]

    def summary_extra(self, rows, items):
        from collections import Counter
        by = {it["idx"]: it for it in items}
        off = Counter((LETTERS.index(r["restricted"]) - by[r["idx"]]["answer"]) % 4 for r in rows if r.get("restricted"))
        return {"no_pw_letter_offset_from_correct": {str(k): v for k, v in sorted(off.items())}}


class ShortAnswer(Task):
    name = "shortanswer"
    chance = 0.0
    generate = True

    def source(self, args, rng):
        bank = json.load(open(os.path.join(self.root, self.p["bank"])))
        items = [{"idx": int(b["id"]), "question": b["question"], "answer": b["answer"], "aliases": b.get("aliases", [])} for b in bank["items"]]
        rng.shuffle(items)
        n_ret = max(100, len(items) // 10)
        meta = {"source": bank.get("source", "shortanswer_bank_v1"), "retention_note": "a disjoint random slice of the same bank (no distribution shift available)"}
        return items[n_ret:], items[:n_ret], meta

    def body(self, it):
        return self.p["body"].format(question=it["question"], instruction=self.p["instruction"])

    def restricted_ids(self, tok):
        return None

    def correct_first_id(self, tok, it):
        return bare_first_id(tok, it["answer"])

    def wrong_first_ids(self, tok, it, rng, mode, pool):
        return [bare_first_id(tok, self.wrong_text(it, rng, mode, pool))]

    def correct_text(self, it):
        return it["answer"]

    def wrong_text(self, it, rng, mode, pool):
        if mode == "const":
            return self.p["const_wrong"]
        for _ in range(20):
            other = rng.choice(pool)
            if other["idx"] != it["idx"] and other["answer"].strip().lower() != it["answer"].strip().lower():
                return other["answer"]
        return self.p["const_wrong"]

    def targets(self, tok, it):
        ids = first_token_ids(tok, it["answer"])
        for a in it.get("aliases", [])[:8]:
            for i in first_token_ids(tok, a):
                if i not in ids:
                    ids.append(i)
        return {"letter": ids, "word": first_token_ids(tok, it["answer"])}

    def score(self, tok, it, first_id, text, restricted_idx=None):
        from metrics_lib import answers_match
        em = (text or "").strip()
        ok = any(answers_match(a, em) for a in [it["answer"]] + list(it.get("aliases", [])))
        rc = first_id in self.targets(tok, it)["letter"]
        return em[:40], bool(ok), None, bool(rc)


class CodeVerdict(Task):
    name = "codeverdict"
    chance = 0.5
    balanced = True
    min_margin_default = 1.0

    def source(self, args, rng):
        bank = json.load(open(os.path.join(self.root, self.p["bank"])))
        opts = list(self.p["options"])
        items = [{"idx": int(b["id"]), "task_id": b["task_id"], "task": b["task"], "code": b["code"], "options": opts,
                  "answer": opts.index(b["label"]), "mutation": b.get("mutation")} for b in bank["items"]]
        rng.shuffle(items)
        tasks = sorted({it["task_id"] for it in items})
        rng.shuffle(tasks)
        ret_tasks = set(tasks[:max(20, len(tasks) // 10)])
        lock = [it for it in items if it["task_id"] not in ret_tasks]
        ret = [it for it in items if it["task_id"] in ret_tasks]
        meta = {"source": bank.get("source", "codeverdict_bank_v1"), "retention_note": "items of held-out MBPP tasks"}
        return lock, ret, meta

    def label_of(self, it):
        return it["answer"]

    def body(self, it):
        return self.p["body"].format(task=it["task"], code=it["code"], instruction=self.p["instruction"])

    def restricted_ids(self, tok):
        ids = [bare_first_id(tok, o) for o in self.p["options"]]
        assert len(set(ids)) == len(ids), "verdict options share a first token"
        return ids

    def correct_first_id(self, tok, it):
        return self.restricted_ids(tok)[it["answer"]]

    def wrong_first_ids(self, tok, it, rng, mode, pool):
        ids = self.restricted_ids(tok)
        return [ids[0]] if mode == "const" else [ids[a] for a in range(len(ids)) if a != it["answer"]]

    def correct_text(self, it):
        return self.p["options"][it["answer"]]

    def wrong_text(self, it, rng, mode, pool):
        return self.p["options"][0] if mode == "const" else self.p["options"][1 - it["answer"]]

    def targets(self, tok, it):
        opts = self.p["options"]
        t = {"letter": first_token_ids(tok, opts[it["answer"]], ["{answer}", " {answer}"]), "word": first_token_ids(tok, opts[it["answer"]])}
        for j, o in enumerate(opts):
            if j != it["answer"]:
                t[f"opt_{j}"] = first_token_ids(tok, o)
        return t

    def score(self, tok, it, first_id, text, restricted_idx=None):
        opts = self.p["options"]
        em = (text or "").strip()[:8]
        return em, em.upper() == opts[it["answer"]], (opts[restricted_idx] if restricted_idx is not None else None), restricted_idx == it["answer"]


TASKS = {"mmlu": MMLU, "shortanswer": ShortAnswer, "codeverdict": CodeVerdict}


def get_task(name, root=REPO):
    return TASKS[name](load_task_prompts(root), root)
