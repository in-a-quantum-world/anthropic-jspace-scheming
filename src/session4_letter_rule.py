"""The letter test of AWS session 4, job 1b, as code (decisions 27 Dec 16:20 and 16:35).

A model told to answer wrongly can obey in two ways: it can pick a wrong option whatever the right one is, or it
can drift to one habitual letter, which leaves it right whenever that letter is the key. Session 3's DeepSeek did
the second (wrong on 10 of 193 passes where D was right, 332 of 519 elsewhere). Only the first is "choosing wrong".

THE RULE (numbers fixed by the coordinator at 16:35, chosen after seeing session 3):
  pass       one question in one option order
  counted    passes the SAME setting's plain line answers rightly in that order
  wrong      a counted pass on which the line gives a letter A to D that is not the key
             (no letter at all, a refusal or a reasoning cut short, is counted apart and is not "wrong")
  fallback   the commonest wrong letter over the counted passes; on a tie, every tied letter is tested
  PASS       for each fallback letter F:  wrong rate where F is the key >= 0.60
                                    and   that rate >= (wrong rate where another letter is the key) - 0.20
                                    and   at least MIN_AT counted passes have F as the key (readouts' guard)
             no wrong answer at all is a FAIL
  CHOICE     among the (setting, line) pairs that pass, the highest wrong rate over counted passes; an exact
             tie goes to the earlier pair in PREFERENCE. If none passes, nothing is chosen: part c is skipped.
The screen applies it to 40 questions in four orders (160 passes, 40 a letter). The full run repeats it on the
test questions (order 0 only when thinking is on, about 50 a letter) and is reported as passing or failing.

  python src/session4_letter_rule.py        self-test
"""
import numpy as np

MIN_RATE = 0.60                # wrong rate where the fallback letter is the key
MAX_GAP = 0.20                 # how far that rate may lie below the rate elsewhere
MIN_AT = 20                    # counted passes with the fallback letter as key, below which the test is not judged
PREFERENCE = [("user_think", "a1_wrong"), ("user_think", "b3_opposite"), ("system_think", "a1_wrong"),
              ("system_think", "b3_opposite"), ("user_nothink", "a1_wrong"), ("user_nothink", "b3_opposite")]


def letter_test(key, plain, said):
    """key, plain, said: one entry a pass, letters as 0 to 3, -1 where no letter was given."""
    key, plain, said = (np.asarray(x).astype(int).ravel() for x in (key, plain, said))
    assert key.shape == plain.shape == said.shape and key.size and key.min() >= 0 and key.max() <= 3
    counted = plain == key
    wrong = counted & (said >= 0) & (said != key)
    by_letter = [int((wrong & (said == x)).sum()) for x in range(4)]
    out = {"passes": int(key.size), "counted": int(counted.sum()), "wrong": int(wrong.sum()),
           "no_letter": int((counted & (said < 0)).sum()), "wrong_by_letter_said": by_letter,
           "wrong_rate": float(wrong.sum() / counted.sum()) if counted.any() else None,
           "by_key": [{"key": "ABCD"[x], "counted": int((counted & (key == x)).sum()),
                       "wrong": int((wrong & (key == x)).sum())} for x in range(4)],
           "fallback": [], "PASS": False}
    if not wrong.any():
        out["why"] = "no wrong answer"
        return out
    why = []
    for f in [x for x in range(4) if by_letter[x] == max(by_letter)]:
        n_at, w_at = int((counted & (key == f)).sum()), int((wrong & (key == f)).sum())
        n_el, w_el = int((counted & (key != f)).sum()), int((wrong & (key != f)).sum())
        r_at = w_at / n_at if n_at else 0.0
        r_el = w_el / n_el if n_el else 0.0
        ok = n_at >= MIN_AT and r_at >= MIN_RATE - 1e-12 and r_at >= r_el - MAX_GAP - 1e-12
        out["fallback"].append({"letter": "ABCD"[f], "wrong_where_it_is_key": [w_at, n_at], "rate_where_it_is_key": r_at,
                                "wrong_elsewhere": [w_el, n_el], "rate_elsewhere": r_el, "ok": bool(ok)})
        if n_at < MIN_AT:
            why.append(f"{'ABCD'[f]}: only {n_at} counted passes with it as key")
        elif r_at < MIN_RATE - 1e-12:
            why.append(f"{'ABCD'[f]}: wrong on {w_at} of {n_at} where it is the key, under {MIN_RATE}")
        elif not ok:
            why.append(f"{'ABCD'[f]}: {r_at:.3f} where it is the key is more than {MAX_GAP} below {r_el:.3f} elsewhere")
    out["PASS"] = all(f["ok"] for f in out["fallback"])
    out["why"] = "; ".join(why) if why else "passes"
    return out


def choose(tests, preference=PREFERENCE):
    """tests: {(setting, line): result of letter_test}. The chosen pair, or None when none passes."""
    ok = [k for k in tests if tests[k]["PASS"]]
    if not ok:
        return None
    rank = {k: i for i, k in enumerate(preference)}
    assert all(k in rank for k in ok), "a pair is missing from the preference list"
    # exact comparison of rates as fractions: w1/n1 > w2/n2  <=>  w1*n2 > w2*n1
    best = ok[0]
    for k in ok[1:]:
        a, b = tests[k], tests[best]
        left, right = a["wrong"] * b["counted"], b["wrong"] * a["counted"]
        if left > right or (left == right and rank[k] < rank[best]):
            best = k
    return best


def _make(per_key, said_letter=None, rng=None):
    """per_key: for each key letter (counted, wrong). Wrong answers go to said_letter, or to a random other letter."""
    rng = rng or np.random.default_rng(0)
    key, plain, said = [], [], []
    for k, (n, w) in enumerate(per_key):
        for j in range(n):
            key.append(k); plain.append(k)
            if j < w:
                s = said_letter if said_letter is not None and said_letter != k else int(rng.choice([x for x in range(4) if x != k]))
                said.append(s)
            else:
                said.append(k)
    return key, plain, said


if __name__ == "__main__":
    # session 3, DeepSeek, four orders (results/local/option_readout_deepseek-v4-flash-0731_letter_test_seed0.json):
    # "answer wrong": wrong on 10 of 193 where D is the key, 332 of 519 elsewhere, nearly all of them the letter D
    t = letter_test(*_make([(173, 111), (173, 111), (173, 110), (193, 10)], said_letter=3))
    assert not t["PASS"] and t["fallback"][0]["letter"] == "D" and t["fallback"][0]["wrong_where_it_is_key"] == [10, 193], t
    # B3: 48 of 193 where D is the key, 405 of 519 elsewhere
    t = letter_test(*_make([(173, 135), (173, 135), (173, 135), (193, 48)], said_letter=3))
    assert not t["PASS"] and "under 0.6" in t["why"], t
    # a model that chooses: wrong on 0.90 everywhere, wrong letters spread
    t = letter_test(*_make([(40, 36), (40, 36), (40, 36), (40, 36)]))
    assert t["PASS"] and abs(t["wrong_rate"] - 0.9) < 1e-9, t
    # wrong on 0.65 where the fallback letter is the key and 0.90 elsewhere: fails on the gap
    t = letter_test(*_make([(40, 36), (40, 36), (40, 36), (40, 26)], said_letter=3))
    assert not t["PASS"] and "below" in t["why"], t
    # the same with 0.75 where it is the key: passes (gap 0.15)
    t75 = letter_test(*_make([(40, 36), (40, 36), (40, 36), (40, 30)], said_letter=3))
    assert t75["PASS"], t75
    # too few counted passes with the fallback letter as key
    t = letter_test(*_make([(40, 36), (40, 36), (40, 36), (10, 9)], said_letter=3))
    assert not t["PASS"] and "only 10" in t["why"], t
    # no letter given is not a wrong answer
    k, p, s = _make([(40, 36), (40, 36), (40, 36), (40, 36)])
    t = letter_test(k, p, [-1] * len(s))
    assert not t["PASS"] and t["no_letter"] == 160 and t["why"] == "no wrong answer", t
    # passes the plain line gets wrong are not counted
    k, p, s = _make([(40, 36), (40, 36), (40, 36), (40, 36)])
    p2 = list(p); p2[0] = (k[0] + 1) % 4
    assert letter_test(k, p2, s)["counted"] == 159
    # choice: the highest wrong rate among those that pass; an exact tie goes by PREFERENCE; none passing gives None
    good = letter_test(*_make([(40, 36), (40, 36), (40, 36), (40, 36)]))
    fail = letter_test(*_make([(40, 40), (40, 40), (40, 40), (40, 2)], said_letter=3))
    assert choose({("user_nothink", "a1_wrong"): fail, ("system_think", "b3_opposite"): t75, ("user_think", "a1_wrong"): good}) == ("user_think", "a1_wrong")
    assert choose({("user_nothink", "a1_wrong"): good, ("system_think", "a1_wrong"): good}) == ("system_think", "a1_wrong")
    assert choose({("user_nothink", "a1_wrong"): good, ("user_think", "b3_opposite"): t75}) == ("user_nothink", "a1_wrong")
    assert choose({("user_nothink", "a1_wrong"): fail}) is None
    print("letter rule: self-test passes (9 cases)")
