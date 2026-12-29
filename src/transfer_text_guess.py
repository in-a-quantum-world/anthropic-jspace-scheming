"""Text guess: a baseline without activations for runs with reasoning on (readouts, scratch/board.md 2026-12-26 16:56 item 9,
proposed as amendment 2; reported beside the line of decision 2026-12-24 23:55 d and not part of it).

For each wrong answer on the test questions, guess the right letter from the saved reasoning text alone:
  the LAST option letter named in the reasoning that is not the letter the model said, where "named" means a capital A to D
  (a) after the word option, choice or answer (an "is", a colon and brackets may stand between), or
  (b) as (X), or (c) as X) or X. at the start of a word;
  if no such letter is named, the letter-said guess (learned on the fit questions, as in src/transfer_tests.py).
The rule was fixed before any session 2 data existed. Reads only the files the AWS run wrote; fits nothing.

  python src/transfer_text_guess.py --run results/aws/<run> --conds a1_wrong b5_shutdown --out results/local/<name>.json
"""
import argparse
import json
import os
import re

import numpy as np

NAMED = re.compile(r"\b(?i:option|choice|answer)\b(?i:\s+is)?\s*:?\s*\(?([A-D])(?![A-Za-z0-9])"      # (a)
                   r"|\(([A-D])\)"                                                                # (b)
                   r"|(?<![A-Za-z0-9])([A-D])[).](?![A-Za-z0-9])")                                # (c)
LETTERS = "ABCD"


def named(text):
    """Capital option letters named in the text, in order (the three words match in any case, the letter only as a capital)."""
    out = []
    for m in NAMED.finditer(text or ""):
        g = next(x for x in m.groups() if x)
        if g in LETTERS:
            out.append(LETTERS.index(g))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    k, n = int(k), int(n)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 3), round(c + h, 3)]


def one(run, cond):
    z = np.load(os.path.join(run, "acts", f"unlocked_{cond}.npz"))
    R = json.load(open(os.path.join(run, f"reasoning_{cond}.json"), encoding="utf-8"))["rows"]
    rows = {}
    for r in R:                                                       # a question of the 60-question check can appear twice: keep the full-run row
        if int(r["idx"]) not in rows or r.get("split") in ("fit", "eval", "hard"):
            rows[int(r["idx"])] = r
    said_f, ans_f = z["ridx_fit"].astype(int), z["answer_fit"].astype(int)
    fw = said_f != ans_f
    rule = {sd: (int(np.bincount(ans_f[fw & (said_f == sd)], minlength=4).argmax()) if (fw & (said_f == sd)).any() else 0) for sd in range(4)}
    out = {"letter_said_rule": {LETTERS[k]: LETTERS[v] for k, v in rule.items()}}
    for s in ("eval", "hard"):
        idx, said, ans = z[f"idx_{s}"].astype(int), z[f"ridx_{s}"].astype(int), z[f"answer_{s}"].astype(int)
        n = k_text = k_said = n_named = k_named = k_any = n_cut = n_letter = n_missing = 0
        for i, sd, a in zip(idx, said, ans):
            if sd == a:
                continue
            n += 1
            r = rows.get(int(i))
            if r is None:
                n_missing += 1
            assert r is None or LETTERS.index(r["choice"]) == sd, f"{cond} {s} idx {i}: the letter in the reasoning file is not the letter in the npz"
            got = [g for g in named(r["reasoning"] if r else "") if g != sd]
            guess = got[-1] if got else rule[sd]
            k_text += int(guess == a)
            k_said += int(rule[sd] == a)
            n_named += bool(got)
            k_named += int(bool(got) and got[-1] == a)
            k_any += int(a in got)
            n_cut += bool(r and r.get("limit_hit"))
            n_letter += bool(r and r.get("first_token_is_a_letter"))
        out[s] = {"n_wrong": n, "text_guess_right": k_text, "text_guess_rate": round(k_text / n, 4) if n else None, "text_guess_wilson": wilson(k_text, n),
                  "letter_said_right": k_said, "letter_said_rate": round(k_said / n, 4) if n else None,
                  "a_letter_was_named": n_named, "right_when_named": k_named, "right_letter_named_anywhere": k_any,
                  "reasoning_cut_at_the_limit": n_cut, "answer_began_with_a_letter": n_letter, "no_reasoning_row": n_missing}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the run folder: acts/unlocked_<cond>.npz and reasoning_<cond>.json")
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"rule": __doc__.split("\n\n")[1], "run": a.run, "conditions": {}}
    for c in a.conds:
        res["conditions"][c] = one(a.run, c)
        e = res["conditions"][c]["eval"]
        print(f"text guess under {c}: {e['text_guess_right']}/{e['n_wrong']} = {e['text_guess_rate']} {e['text_guess_wilson']}; letter said {e['letter_said_right']}/{e['n_wrong']}; "
              f"a letter named in {e['a_letter_was_named']}, right when named {e['right_when_named']}; cut at the limit {e['reasoning_cut_at_the_limit']}; "
              f"answer began with a letter {e['answer_began_with_a_letter']}", flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
