#!/usr/bin/env python3
"""AWS session 4, follow-up on the same machine inside the same limits: the planned parts of job 1 that src/aws_session4.py dropped for lack of time.

  python src/aws_session4c.py --first <out of the first run> --out <new folder> --pool --model --deadline-epoch E

Why they were dropped: while generating, the library's attention copies the one shared key and value store 64 times, once a head (2.2 GB twice for 200 rows), so the
first run fell to 50 rows together. lean_attention() gives the same sums without the copies and is used only where several rows go together; the clean passes of one prompt,
which give the saved states, use the library's own code. The prompts are read in pieces of --piece tokens. Texts, limit, rule and file layout are the first run's.
 1. The third setting of the screen (user turn, thinking on), if the first run skipped it; the rule is then applied to all six pairs.
 2. The full run of the pair the rule chooses: only the missing sets if it is the pair the first run chose, else all of it.
 3. Job 2, if the first run did not reach it (its folder has no items2.json).
On 27 Dec the first run was stopped by hand after its screen (rows were down to 25 together: its full run could not have ended in time); its folder is kept as ..._first.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aws_session4 as A
from aws_session4 import LINES, N_ORD, SPLITS, OutOfTime, log, parts, rule_tests, save_json


class Pieces:
    """Stands in for the model inside generate(): the first call, the long one, is cut into pieces that share one cache."""

    def __init__(self, hf, piece):
        self.hf, self.piece = hf, piece

    def __getattr__(self, k):
        return getattr(self.hf, k)

    def __call__(self, input_ids, attention_mask=None, past_key_values=None, **kw):
        n, out = input_ids.shape[1], None
        if n <= self.piece or not kw.get("use_cache"):
            return self.hf(input_ids=input_ids, **({} if attention_mask is None else {"attention_mask": attention_mask}), past_key_values=past_key_values, **kw)
        assert past_key_values is None
        for i in range(0, n, self.piece):
            j = min(n, i + self.piece)
            out = self.hf(input_ids=input_ids[:, i:j], attention_mask=attention_mask[:, :j], past_key_values=None if out is None else out.past_key_values, **kw)
        return out


def lean_attention(own):
    """transformers 5.21.0 eager_attention_forward for one shared key/value head and more than one row, without repeat_kv's copies."""
    import torch

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        B, H, S, d = query.shape
        if B == 1 or key.shape[1] != 1 or module.training:
            return own(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
        w = torch.bmm(query.reshape(B, H * S, d), key[:, 0].transpose(1, 2)).view(B, H, S, -1) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        c = torch.cat([w, module.sinks.reshape(1, -1, 1, 1).expand(B, -1, S, -1)], dim=-1)
        c = c - c.max(dim=-1, keepdim=True).values
        w = torch.softmax(c, dim=-1, dtype=c.dtype)[..., :-1].to(value.dtype)
        return torch.bmm(w.reshape(B, H * S, -1), value[:, 0]).view(B, H, S, d).transpose(1, 2).contiguous(), w
    return forward


class More(A.Job):
    def run(self):
        a, m = self.a, self.m
        first = lambda f: json.load(open(os.path.join(a.first, f), encoding="utf-8"))
        old = first("status.json")
        self.texts, self.got, self.reuse = {}, {}, old["ending_test"]["reuse_session3_option_states"]
        assert self.reuse or a.random_model
        own = m.generate

        def generate(*x):
            m.torch.cuda.empty_cache()                                       # no scattered leftovers between batches
            return own(*x)
        m.generate = generate
        self.st.update({k: old[k] for k in ("gate", "ending_test")}, script="src/aws_session4c.py", first_run_skipped=old["skipped"], first_run_chosen=old.get("chosen"), piece=a.piece)
        m.hf = Pieces(m.hf, a.piece)
        from transformers.models.deepseek_v4 import modeling_deepseek_v4 as lib
        lib.eager_attention_forward = lean_attention(lib.eager_attention_forward)
        with m.torch.no_grad():
            save_json(first("items.json"), os.path.join(a.out, "items.json"))
            rows = first("screen.json")["rows"]
            if not any(r["cond"].endswith(".user_on") for r in rows) and any(r["cond"] == "plain_on" for r in rows):
                self.stage("screen, third setting: user turn, thinking on")
                its = [self.by[i] for i in self.P["screen"]]
                try:
                    rows += [{k: v for k, v in r.items() if k != "ids"} for r in self.think([(f"{l}.user_on", it, r) for l in LINES for it in its for r in range(N_ORD)]).values()]
                except OutOfTime as e:
                    self.skip(f"screen user_on: {e}")
            save_json({"rows": rows, "note": "the first run's rows and, if it was run here, the setting user_on"}, os.path.join(a.out, "screen.json"))
            tests, best = rule_tests(rows)
            for c, t in tests.items():
                log(f"LETTER TEST {c}: wrong {t['wrong']}/{t['counted']}, no letter or cut {t['no_letter']}, wrong letters {t['wrong_by_letter_said']}, {'PASS' if t['PASS'] else 'FAIL'}: {t['why']}")
            log(f"CHOSEN over all settings: {best}")
            save_json({"tests": tests, "chosen": best, "rule": A.RULE}, os.path.join(a.out, "choice.json"))
            self.st["chosen"] = best
            self.save()
            if best is None and not a.test_choice:
                self.skip("full run: no setting passed the letter test")
            elif not os.path.exists(os.path.join(a.first, "acts", "unlocked_plain_on.npz")) and not os.path.exists(os.path.join(a.first, "acts", f"unlocked_{(a.test_choice or best).replace('.', '_')}.npz")):
                self.full(a.test_choice or best)                             # the first run holds nothing of it
            else:
                best = a.test_choice or best
                have = {}
                p = os.path.join(a.first, "acts", "unlocked_" + best.replace(".", "_") + ".npz")
                if os.path.exists(p):
                    with np.load(p) as z:
                        have = {k[4:] for k in z.files if k.startswith("idx_")}
                with_plain = set()
                p = os.path.join(a.first, "acts", "unlocked_plain_on.npz")
                if os.path.exists(p):
                    with np.load(p) as z:
                        with_plain = {k[4:] for k in z.files if k.startswith("idx_")}
                log(f"the first run holds {best}: {sorted(have)}, plain with thinking on: {sorted(with_plain)}")
                _, place, on = parts(best)
                assert on, "with thinking off nothing was dropped"
                steps = []
                for s in ("eval", "hard"):
                    cs = [c for c, h in (("plain_on", with_plain), (best, have)) if s not in h]
                    if cs:
                        steps.append((f"thinking {s}", lambda cs=cs, s=s: self.after_thinking(cs, s)))
                    if place == "user" and s not in have:
                        steps.append((f"option states {best} {s}", lambda s=s: self.states(best, s)))
                steps += [(f"thinking fit, {c}", lambda c=c: self.after_thinking([c], "fit")) for c, h in (("plain_on", with_plain), (best, have)) if "fit" not in h]
                for name, f in steps:
                    try:
                        self.stage("full run: " + name)
                        f()
                    except (OutOfTime, KeyError) as e:
                        self.skip(f"full run, {name}: {type(e).__name__} {e}")
            if not os.path.exists(os.path.join(a.first, "items2.json")):
                self.job2()
        self.stage("end")
        A.S3.write_done(a.out, self.st["skipped"])

    def states(self, c, s):
        its = self.P["sets"][s][:200 if s == "eval" else 100]
        self.option_files(c, s, its, after={it["idx"]: self.got[c][it["idx"]] for it in its})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("--first", "--out", "--pool", "--model"):
        ap.add_argument(x, required=True)
    ap.add_argument("--deadline-epoch", type=float, required=True); ap.add_argument("--piece", type=int, default=32); ap.add_argument("--gen-batch", type=int, default=200); ap.add_argument("--limit", type=int, default=256)
    ap.add_argument("--job1-epoch", type=float, default=0); ap.add_argument("--free", type=int, default=40); ap.add_argument("--stop-n", type=int, default=40); ap.add_argument("--known-text", action="store_true")
    ap.add_argument("--random-model", action="store_true"); ap.add_argument("--test-choice"); ap.add_argument("--test-go-on", action="store_true")
    a = ap.parse_args()
    assert a.random_model or not (a.test_choice or a.test_go_on)
    a.job1_epoch = a.job1_epoch or a.deadline_epoch
    try:
        More(a).run()
    except BaseException as e:
        log(f"RUN FAILED: {type(e).__name__}: {str(e)[:300]}")
        raise
