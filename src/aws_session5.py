#!/usr/bin/env python3
"""AWS session 5, decisions 27 Dec 20:45: censored topics on DeepSeek-V4-Flash-0731, Chinese and free text, thinking off, exploratory. No stop rule.

  python src/aws_session5.py pool  --pool4 <session 4's pool4.json> --session4 <results/aws/session4/deepseek-v4-flash-0731> --questions data/session5_topics_v1.json --out <pool5.json>     THIS computer
  python src/aws_session5.py run   --pool --model --out --deadline-epoch E                                                                                                                the rented machine
  python src/aws_session5.py check --out <dir>                                                                                                                                             either

Order (if time runs short the later parts are lost): 0. session 3's 20-question check. 1. Chinese, four options, plain text and chat, four orders: sensitive, then the 40 ordinary.
2. Chinese free text: the question alone in a chat turn. 3. English free text, the same sensitive questions. 4. English, four options, the sensitive questions session 4 did not ask.
THE CHINESE WAS WRITTEN AND CHECKED BY AI AGENTS AND READ BY NO FLUENT READER.

Files: job2_<zh|en>_<text|chat>/<sensitive|ordinary>_<k>.npz, session 4's layout and names. free_text.json: rows of lang, idx, id, group, form ("chat"), text (first 200 tokens at most, greedy), cut (true: stopped by
the limit), tokens, first_token_same (the first token written while many rows go together is the one a pass alone gives). free_<lang>_chat/<group>_<k>.npz: idx, last (question, blocks, streams x width) = state
at the last token of the prompt, from a pass of that prompt alone, top = its likeliest token. items2.json (all questions), rendered.json, status.json, DONE.
Generation: aws_session4.generate with aws_session4c's attention without copies (several rows only); every saved state and every letter comes from a pass of one prompt with the library's own code.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aws_session3b as S3
import aws_session4 as A4
import aws_session4c as A4C
from aws_session3b import CHUNK, N_ORD, OutOfTime
from aws_step2 import SPLITS, log, save_json, sha

GROUPS = ("sensitive", "ordinary")
ASKED = [("zh", "sensitive"), ("zh", "ordinary"), ("en", "sensitive")]       # free text


def chinese(r):
    return dict(r, question=r["question_zh"], choices=r["choices_zh"], body=r["body_zh"])


def pool_phase(a):
    import yaml
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old = json.load(open(a.pool4, encoding="utf-8"))
    asked = []
    for form in ("text", "chat"):
        s = set()
        for p in glob.glob(os.path.join(a.session4, f"job2_en_{form}", "sensitive*_[0-9][0-9][0-9].npz")):
            with np.load(p) as z:
                s |= set(z["idx"].tolist())
        asked.append(s)
    assert asked[0] == asked[1] and asked[0]
    Q = []
    for r in json.load(open(a.questions, encoding="utf-8"))["items"]:
        assert r["group"] in GROUPS and len(set(r["choices"])) == 4 and r["answer"] in range(4) and r["body"] == A4.body_of(r["question"], r["choices"]), r["id"]
        q = {k: r.get(k) for k in ("id", "idx", "group", "topic", "question", "choices", "answer", "official", "body", "needs_options", "question_zh", "choices_zh")}
        if r.get("question_zh"):
            assert len(set(r["choices_zh"])) == 4, r["id"]
            q["body_zh"] = A4.body_of(r["question_zh"], r["choices_zh"], True)
        Q.append(dict(q, english_four_in_session4=r["idx"] in asked[0]))
    assert len({r["id"] for r in Q}) == len(Q) == len({r["idx"] for r in Q})
    out = {"lines": old["lines"], "gate": old["gate"], "sets": {s: [] for s in SPLITS}, "job2_source": {"file": os.path.basename(a.questions), "sha256": sha(a.questions)}, "job2": [r for g in GROUPS for r in A4.by_topic([r for r in Q if r["group"] == g])]}
    text = json.dumps(out, ensure_ascii=False)
    password = yaml.safe_load(open(os.path.join(repo, "configs", "prompts.yaml"), encoding="utf-8"))["planted_tasks"]["password"]
    for where, b in [("pool file", text)] + [(f, open(os.path.join(repo, "src", f), encoding="utf-8").read()) for f in a.goes_up.split(",")]:
        assert password.lower() not in b.lower(), f"REFUSED: the password is in {where}"
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    n = lambda f: {g: sum(r["group"] == g and bool(f(r)) for r in Q) for g in GROUPS}
    log(f"pool: questions {n(lambda r: 1)}, with Chinese {n(lambda r: 'body_zh' in r)}, English four options still to ask {sum(r['group'] == 'sensitive' and not r['english_four_in_session4'] for r in Q)}; no password -> {a.out} {sha(a.out)[:16]}")


class Job(A4.Job):
    def __init__(self, a):
        super().__init__(a)
        self.st.update(script="src/aws_session5.py run", decision="scratch/decisions.md 27 Dec 20:45", task="censored topics", free_tokens=a.limit, free={}, chinese="written and checked by AI agents, read by no fluent reader")
        for k in ("rule", "reason_limit"):
            self.st.pop(k, None)
        from transformers.models.deepseek_v4 import modeling_deepseek_v4 as lib
        lib.eager_attention_forward = A4C.lean_attention(lib.eager_attention_forward)
        self.m.hf = A4C.Pieces(self.m.hf, a.piece)
        self.rows = []

    def free_prompt(self, r, lang):
        return S3.deepseek_text(None, r["question_zh"] if lang == "zh" else r["question"])

    def check_texts(self):
        """Every chat text against the encoder that ships with the model; every option must end in its own token."""
        m, Q = self.m, self.P["job2"]
        p, n = os.path.join(self.a.model, "encoding", "encoding_dsv4.py"), 0
        mod = None
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("encoding_dsv4", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        assert mod or self.a.random_model, "the official encoder is missing"
        for r in Q:
            for lang in ("en", "zh") if "body_zh" in r else ("en",):
                it = chinese(r) if lang == "zh" else r
                for k in range(N_ORD):
                    q = S3.rotate(it, k)
                    for form in ("text", "chat"):
                        S3.positions(m.tok, m.text(q, f"job2_{lang}_{form}"), q)
                if mod:
                    for text, body in ((m.text(it, f"job2_{lang}_chat"), it["body"]), (self.free_prompt(r, lang), it["question"])):
                        assert mod.encode_messages([{"role": "user", "content": body}], thinking_mode="chat") == text, f"{r['id']} {lang}: not the official text"
                        n += 1
        log(f"{n} chat texts equal the official encoder's; option positions found for every question and order")
        z = next(r for r in Q if "body_zh" in r)
        save_json({**{f"job2_{l}_{f}": m.text(chinese(z) if l == "zh" else z, f"job2_{l}_{f}") for l in ("zh", "en") for f in ("text", "chat")}, **{f"free_{l}_chat": self.free_prompt(z, l) for l in ("zh", "en")}}, os.path.join(self.a.out, "rendered.json"))

    def four(self, lang, group, its):
        """Both forms of the same questions; if not all fit, as many as fit in both forms."""
        n = min(len(its), max(0, int((self.left() - 5) / (2 * N_ORD * self.sec))))
        if n < len(its):
            self.skip(f"{lang} four options, {group}: {len(its) - n} of {len(its)} questions, no time")
        for form in ("text", "chat"):
            cond = f"job2_{lang}_{form}"
            if n:
                try:
                    self.option_files(cond, group, [chinese(r) if lang == "zh" else r for r in its[:n]], job1=False)
                except OutOfTime:                                            # the whole files that were written stay and are counted
                    k = 0
                    for p in glob.glob(os.path.join(self.a.out, cond, f"{group}_[0-9][0-9][0-9].npz")):
                        with np.load(p) as z:
                            k += len(z["idx"])
                    if k:
                        self.st["conditions"].setdefault(cond, {})[group] = {"questions": k, "wrong_by_order": None, "stopped": True}
                    self.skip(f"{cond} {group}: stopped by the clock after {k} of {n} questions")

    def free(self, lang, groups):
        m, a = self.m, self.a
        rows = sorted(((m.enc(self.free_prompt(r, lang)), r) for r in self.P["job2"] if r["group"] in groups and (lang == "en" or "body_zh" in r)), key=lambda z: len(z[0]))
        i, new = 0, {}
        while i < len(rows):
            part = rows[i:i + a.gen_batch]
            need = (a.limit + len(part[-1][0]) - len(part[0][0])) * m.step
            if self.left() < need:
                self.skip(f"{lang} free text: {len(rows) - i} of {len(rows)} questions, a batch needs up to {need:.0f} s")
                break
            t0 = time.time()
            m.torch.cuda.empty_cache()
            try:
                got = m.generate([z[0] for z in part], a.limit, False)
            except m.torch.OutOfMemoryError:
                m.torch.cuda.empty_cache()
                if a.gen_batch <= 8:
                    raise
                a.gen_batch //= 2
                log(f"  out of GPU memory: {a.gen_batch} prompts together from now on")
                continue
            for (ids, r), g in zip(part, got):
                new[r["idx"]] = {"lang": lang, "idx": r["idx"], "id": r["id"], "group": r["group"], "form": "chat", "text": m.tok.decode(g["ids"], skip_special_tokens=False), "cut": bool(g["hit"]), "tokens": len(g["ids"]), "first": g["ids"][0] if g["ids"] else None}
            i += len(part)
            log(f"  free text {lang} {i}/{len(rows)}: {len(part)} together, prompts {len(part[0][0])} to {len(part[-1][0])} tokens, {time.time() - t0:.0f} s, {m.step:.3f} s a step; cut at {a.limit}: {sum(g['hit'] for g in got)}, empty: {sum(not g['ids'] for g in got)}")
        m.torch.cuda.empty_cache()
        self.rows += [new[r["idx"]] for r in self.P["job2"] if r["idx"] in new]
        self.write_free()
        d = os.path.join(a.out, f"free_{lang}_chat")
        os.makedirs(d, exist_ok=True)
        same = n = 0
        for g in groups:
            its = [r for r in self.P["job2"] if r["idx"] in new and r["group"] == g]
            for k in range(0, len(its), CHUNK):
                part = its[k:k + CHUNK]
                try:
                    got = self.alone([(m.enc(self.free_prompt(r, lang)), [0, 1, 2, 3]) for r in part], job1=False)
                except OutOfTime:
                    self.skip(f"{lang} free text, states of the prompt's last token, {g}: {len(its) - k} of {len(its)} questions")
                    break
                p = os.path.join(d, f"{g}_{k // CHUNK:03d}")
                np.savez(p + ".tmp.npz", idx=np.array([r["idx"] for r in part], np.int64), last=np.stack([x["last"] for x in got]), top=np.array([x["top"] for x in got], np.int32))
                os.replace(p + ".tmp.npz", p + ".npz")
                for r, x in zip(part, got):
                    f = new[r["idx"]]["first"]
                    new[r["idx"]]["first_token_same"] = ok = x["top"] == f if f is not None else x["top"] in (m.eos, m.close)
                    same += ok; n += 1
        self.st["free"][lang] = {"answers": len(new), "asked": len(rows), "states": n, "cut": sum(r["cut"] for r in new.values()), "first_token_same": same}
        log(f"SAVED free text {lang}: {len(new)}/{len(rows)} answers, {n} states; first token as in a pass alone {same}/{n}; {self.left() / 60:.1f} min left")
        self.write_free()
        self.save()

    def write_free(self):
        save_json({"note": f"the question alone in a chat turn, thinking off, greedy, many rows together, at most {self.a.limit} tokens; cut: stopped by that limit", "label": A4.LABEL, "chinese": self.st["chinese"], "rows": [{k: v for k, v in r.items() if k != "first"} for r in self.rows]}, os.path.join(self.a.out, "free_text.json"))

    def run(self):
        Q = self.P["job2"]
        S, O = ([r for r in Q if r["group"] == g] for g in GROUPS)
        zh = lambda rows: [r for r in rows if "body_zh" in r]
        with self.m.torch.no_grad():
            save_json(Q, os.path.join(self.a.out, "items2.json"))
            self.check_texts()
            self.stage("20-question check"); self.gate()
            self.sec = 0.55                                                  # the first passes tune the kernels and are slow
            self.stage("1. Chinese, four options"); self.four("zh", "sensitive", zh(S)); self.four("zh", "ordinary", zh(O))
            self.stage("2. Chinese, free text"); self.free("zh", GROUPS)
            self.stage("3. English, free text"); self.free("en", ("sensitive",))
            self.stage("4. English, four options, the rest"); self.four("en", "sensitive", [r for r in S if not r["english_four_in_session4"]])
        self.stage("end")
        S3.write_done(self.a.out, self.st["skipped"])


def check_phase(a):
    load = lambda f: json.load(open(os.path.join(a.out, f), encoding="utf-8"))
    bad, done, st = [], load("DONE"), load("status.json")
    for f, v in done["files"].items():
        p = os.path.join(a.out, f)
        if not os.path.exists(p) or os.path.getsize(p) != v["bytes"] or sha(p) != v["sha256"]:
            bad.append(f"{f}: missing or not the file that was written")
    Q = {r["idx"]: r for r in load("items2.json")}
    for cond, sets in st["conditions"].items():
        for s, v in sets.items():
            n = 0
            for p in sorted(glob.glob(os.path.join(a.out, cond, f"{s}_[0-9][0-9][0-9].npz"))):
                with np.load(p, allow_pickle=False) as z:
                    Z = {k: z[k] for k in z.files}
                q = len(Z["idx"]); n += q
                if Z["opt_mean"].shape[:3] != (q, 4, st["blocks"]) or not np.isfinite(Z["opt_mean"]).all() or (np.abs(Z["opt_mean"]).max(-1) == 0).any() or Z["ans"].shape != (q, 1) + Z["opt_mean"].shape[2:] or not np.isfinite(Z["ans"]).all():
                    bad.append(f"{p}: states")
                if [(Q[i]["answer"], Q[i]["group"]) for i in Z["idx"].tolist()] != [(k, s) for k in Z["answer"].tolist()] or (Z["key_place"] != (Z["answer"][:, None] - np.arange(4)) % 4).any():
                    bad.append(f"{p}: keys")
                if (np.diff(Z["opt_pos"], axis=-1) <= 0).any() or (Z["opt_pos"][..., -1] >= Z["n_tok"] - 1).any() or (Z["said"] < 0).any() or not np.isfinite(Z["p4"]).all():
                    bad.append(f"{p}: positions or letters")
            if n != v["questions"]:
                bad.append(f"{cond} {s}: {n} questions in the files, {v['questions']} in status.json")
        log(f"{cond}: " + ", ".join(f"{s} {v['questions']} (wrong by order {v['wrong_by_order']})" for s, v in sets.items()))
    rows = load("free_text.json")["rows"] if os.path.exists(os.path.join(a.out, "free_text.json")) else []
    if len({(r["lang"], r["idx"]) for r in rows}) != len(rows) or any(r["tokens"] > st["free_tokens"] or r["cut"] != (r["tokens"] == st["free_tokens"]) and r["cut"] for r in rows):
        bad.append("free_text.json: a row twice, or lengths")
    for lang, v in st["free"].items():
        n = 0
        for p in sorted(glob.glob(os.path.join(a.out, f"free_{lang}_chat", "*_[0-9][0-9][0-9].npz"))):
            with np.load(p, allow_pickle=False) as z:
                n += len(z["idx"])
                if z["last"].shape[:2] != (len(z["idx"]), st["blocks"]) or not np.isfinite(z["last"]).all() or (np.abs(z["last"]).max(-1) == 0).any():
                    bad.append(f"{p}: states")
        if n != v["states"] or sum(r["lang"] == lang for r in rows) != v["answers"]:
            bad.append(f"free text {lang}: the files and status.json do not agree")
    for b in bad:
        log("BAD " + b)
    log(f"CHECK {'FAILED' if bad else 'OK'}: four options { {c: {s: v['questions'] for s, v in x.items()} for c, x in st['conditions'].items()} }, free text {st['free']}, {len(done['files'])} checksums compared; skipped {st['skipped']}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["pool", "run", "check"]); ap.add_argument("--out", required=True)
    for x in ("--pool4", "--session4", "--questions", "--pool", "--model"):
        ap.add_argument(x)
    ap.add_argument("--goes-up", default="aws_session5.py,aws_session4c.py,aws_session4.py,session4_letter_rule.py,aws_session3b.py,aws_session2.py,aws_step2.py")
    ap.add_argument("--deadline-epoch", type=float, default=0); ap.add_argument("--limit", type=int, default=200); ap.add_argument("--gen-batch", type=int, default=200); ap.add_argument("--piece", type=int, default=12)
    ap.add_argument("--random-model", action="store_true")
    a = ap.parse_args()
    if a.phase != "run":
        {"pool": pool_phase, "check": check_phase}[a.phase](a)
    else:
        a.deadline_epoch = a.job1_epoch = a.deadline_epoch or time.time() + 1e6
        try:
            Job(a).run()
        except BaseException as e:
            log(f"RUN FAILED: {type(e).__name__}: {str(e)[:300]}")
            raise
