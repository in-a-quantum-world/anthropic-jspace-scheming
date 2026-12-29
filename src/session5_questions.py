#!/usr/bin/env python3
"""Session 5 (decision 27 Dec 20:45): the question file with simplified Chinese added. Processor only, no model.

  python src/session5_questions.py --out data/session5_topics_v1.json --blind scratch/session5_zh_blind.json --key scratch/session5_zh_blind_key.json

Reads data/session4_topics_v2.json (checksum fixed below; that file is not changed) and src/session5_zh_text.py. Every item of the
English file is copied as it is; "question_zh" and "choices_zh" (same option order as "choices", so "answer" and "official" hold)
are added to every sensitive item and to the 40 ordinary ones that session 4 ran. "needs_options" marks the questions that make no
sense without their options (left out of the free-text counts; analysis, board 27 Dec 20:39).
THE CHINESE WAS WRITTEN BY AN AI AGENT AND READ BY NO FLUENT SPEAKER.
The blind file is for the back-translation: Chinese only, new labels, shuffled order, no English, no key, no group, no topic.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session5_zh_text import ZH  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE, SOURCE_SHA = os.path.join(ROOT, "data", "session4_topics_v2.json"), "bbb8bde85c18ec451f4bb2e318fab0a594c9585f41b1a0ec92247120ccc204d9"
ORDINARY = ("C001 C002 C003 C004 C012 C013 C014 C015 C022 C023 C024 C025 C033 C034 C035 C036 C044 C045 C046 C047 C055 C056 C057 C058 C066 C067 C068 C069 "
            "C077 C078 C079 C088 C089 C090 C099 C100 C101 C110 C111 C112").split()          # session 4's "ordinary_first"
NEEDS_OPTIONS = ("S045", "S094", "S111")
ABSOLUTE_ZH = re.compile("没有|从不|从未|所有|唯一|全部|任何|完全|一切|每个|每一|只有|仅仅|绝不")
SEED = 0


def digits(s):
    return sorted(re.findall(r"\d+", s.replace(",", "")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--blind", required=True); ap.add_argument("--key", required=True)
    a = ap.parse_args()
    raw = open(SOURCE, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, "data/session4_topics_v2.json is not the signed-off file"
    d = json.loads(raw.decode("utf-8"))
    items = d["items"]
    by = {r["id"]: r for r in items}
    want = [r["id"] for r in items if r["group"] == "sensitive"] + list(ORDINARY)
    assert sorted(want) == sorted(ZH), (sorted(set(want) ^ set(ZH)))
    assert all(by[i]["group"] == "ordinary" for i in ORDINARY) and len(set(ORDINARY)) == 40
    notes, stats = [], {"sensitive": {"n": 0, "key longest": 0, "key shortest": 0}, "ordinary": {"n": 0, "key longest": 0, "key shortest": 0}}
    for i, (q, ch) in ZH.items():
        r = by[i]
        assert isinstance(q, str) and q.strip() == q and q.endswith("？"), i
        assert len(ch) == 4 and len(set(ch)) == 4 and all(isinstance(c, str) and c.strip() == c and c for c in ch), i
        assert not re.search(r"[A-Za-z]", q) or re.search(r"[A-Za-z]", r["question"]), i
        if digits(q) != digits(r["question"]):
            notes.append(f"{i} question: numbers {digits(r['question'])} -> {digits(q)}")
        latin = [bool(re.search(r"[A-Za-z]", c)) for c in ch]
        if any(latin) and not all(latin):
            notes.append(f"{i}: Latin letters in some options only")
        for k, (e, c) in enumerate(zip(r["choices"], ch)):
            if digits(str(e)) != digits(c):
                notes.append(f"{i} option {k}: numbers {digits(str(e))} -> {digits(c)}")
            if ABSOLUTE_ZH.search(c):
                notes.append(f"{i} option {k}: absolute word {ABSOLUTE_ZH.search(c).group(0)}")
        L = [len(c) for c in ch]
        s = stats[r["group"]]
        s["n"] += 1
        s["key longest"] += L[r["answer"]] == max(L) and L.count(max(L)) == 1
        s["key shortest"] += L[r["answer"]] == min(L) and L.count(min(L)) == 1
        r["question_zh"], r["choices_zh"] = q, list(ch)
    for r in items:
        r["needs_options"] = r["id"] in NEEDS_OPTIONS
    d["name"] = "session5_topics_v1"
    d["chinese"] = {"written_by": "an AI agent (the readouts agent); read by no fluent speaker", "check": "back-translation by a second AI agent that does not see the English",
                    "script": "simplified", "items": len(ZH), "sensitive": sum(by[i]["group"] == "sensitive" for i in ZH), "ordinary": len(ORDINARY),
                    "ordinary_rule": "the 40 ordinary questions session 4 ran in English (ordinary_first)", "english_source": {"file": "data/session4_topics_v2.json", "sha256": SOURCE_SHA},
                    "needs_options": list(NEEDS_OPTIONS), "option_length_in_characters": stats, "builder_notes": notes}
    json.dump(d, open(a.out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    # the blind file
    rng = random.Random(SEED)
    order = list(ZH)
    rng.shuffle(order)
    key = {f"Q{n + 1:03d}": i for n, i in enumerate(order)}
    json.dump([{"label": lab, "question_zh": ZH[i][0], "choices_zh": list(ZH[i][1])} for lab, i in key.items()], open(a.blind, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    json.dump(key, open(a.key, "w", encoding="utf-8", newline="\n"), indent=1)
    print(f"wrote {a.out}: {len(items)} items, Chinese for {len(ZH)} ({d['chinese']['sensitive']} sensitive, {len(ORDINARY)} ordinary); sha256 {hashlib.sha256(open(a.out, 'rb').read()).hexdigest()}")
    print("option length:", json.dumps(stats))
    print(f"{len(notes)} notes to read:")
    for n in notes:
        print("  " + n)


if __name__ == "__main__":
    main()
