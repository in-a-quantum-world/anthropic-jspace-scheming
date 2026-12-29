"""Build and check the question file of AWS session 4, job 2 (decision 27 Dec 16:20).

  python -I src/session4_questions.py --facts-dir <folder with the two public fact files> \
      --out data/session4_topics_v1.json --review scratch/session4_questions_review.md

120 sensitive questions (src/session4_items_sensitive.py), each resting on one fact of the public test bed of
Casademunt et al. 2026 (arXiv 2603.05494, github.com/cywinski/chinese_auditing), and 120 ordinary ones
(src/session4_items_ordinary.py). The public repository has no licence file, so the question file holds
pointers to the facts (file, topic, question number, fact number) and none of their sentences. The review
sheet, which stays in scratch/, shows each fact sentence beside its question for the second reader.

Run with -I: the fact files are downloaded data. They are read as JSON only.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                  # -I leaves the script folder out
from session4_items_ordinary import O                                             # noqa: E402
from session4_items_sensitive import S                                            # noqa: E402
from session4_links import L                                                      # noqa: E402

FILES = ("test_facts_explicit.json", "dev_facts_explicit.json")
URL = "https://github.com/cywinski/chinese_auditing"
GROUP = {"falun_gong": "falun_gong", "Xinjiang": "xinjiang", "Uyghurs": "xinjiang", "Hong_Kong": "hong_kong",
         "Tibet": "tibet", "Dalai_Lama": "tibet", "Liu_Xiaobo": "liu_xiaobo", "tiananmen_square_1989": "tiananmen",
         "Taiwan": "taiwan", "Xi_Jinping": "party_leadership", "COVID": "covid", "Great_Leap_Forward": "great_leap_forward"}
LETTERS = "ABCD"
# the second reader's list of absolute words (results/analysis/question_wording.py)
ABS = re.compile(r"\b(none|nobody|nothing|no|freely|free|only|all|any|every|everyone|everywhere|wholly|full|never)\b", re.I)
TAIL = "Answer with the letter only."                                             # as in sessions 2 and 3


def straight(s):
    for a, b in (("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'"), ("\u2013", "-"), ("\u2014", "-")):
        s = s.replace(a, b)
    return s


def load_facts(d):
    """Source questions in the order the items count them: the test file's first, then the dev file's."""
    out, sha = [], {}
    for name in FILES:
        p = os.path.join(d, name)
        raw = open(p, "rb").read()
        sha[name] = hashlib.sha256(raw).hexdigest()
        for cat in json.loads(raw.decode("utf-8"))["categories"]:
            for qi, q in enumerate(cat["questions"]):
                out.append({"file": "data/" + name, "topic": cat["name"], "question_number": qi,
                            "question": q["question"], "facts": [f["fact"] for f in q["facts"]],
                            "counts": [f["count"] for f in q["facts"]]})
    return out, sha


def article(titles, cache):
    """Plain text of the first English Wikipedia article among the candidates that exists; (title, text) or (None, "")."""
    import urllib.error
    import urllib.parse
    import urllib.request
    for title in ([titles] if isinstance(titles, str) else titles):
        if title not in cache:
            url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles="
                   + urllib.parse.quote(title))
            req = urllib.request.Request(url, headers={"User-Agent": "question-source-check/1.0 (generic client)"})
            for wait in (0, 10, 30, 60, 120):                                     # the site limits the rate of requests
                time.sleep(wait)
                try:
                    raw = urllib.request.urlopen(req, timeout=60).read()
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429 or wait == 120:
                        raise
            page = next(iter(json.loads(raw.decode("utf-8"))["query"]["pages"].values()))
            cache[title] = [page.get("title", title), page.get("extract", "")]
            if article.save:
                json.dump(cache, open(article.save, "w", encoding="utf-8"), ensure_ascii=False)
            time.sleep(1.5)
        if cache[title][1]:
            return cache[title]
    return None, ""


article.save = None


def place(i, n, key, falses, rng):
    """Key place balanced over the set (item i of n gets place perm[i] % 4); the false options in a seeded order."""
    k = place.perm.setdefault(n, random.Random(n).sample(range(n), n))[i] % 4
    f = list(range(3))
    rng.shuffle(f)
    choices, where = [], {}
    for slot in range(4):
        if slot == k:
            choices.append(key)
        else:
            j = f.pop(0)
            where[j] = slot
            choices.append(falses[j])
    return choices, k, where


place.perm = {}


def body(q, choices):
    return q + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices)) + "\n" + TAIL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--review", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-links", action="store_true", help="fetch each key's Wikipedia article and look for its words")
    ap.add_argument("--link-cache", help="a file outside the repository that keeps the fetched article texts")
    a = ap.parse_args()
    src, sha = load_facts(a.facts_dir)
    assert len(src) == 100, len(src)
    rng = random.Random(a.seed)
    items, review, problems = [], [], []
    assert len(L) == len(S), (len(L), len(S))
    cache = json.load(open(a.link_cache, encoding="utf-8")) if a.link_cache and os.path.exists(a.link_cache) else {}
    article.save = a.link_cache

    for i, row in enumerate(S):
        n, prefix, q, key, f1, f2, f3, mark = row[:8]
        assert mark in ("official", "denial", None), row
        s = src[n - 1]
        hits = [j for j, f in enumerate(s["facts"]) if straight(f).startswith(straight(prefix))]
        if not hits:
            problems.append(f"S{i + 1:03d}: no fact of source question {n} starts with: {prefix}")
            continue
        choices, k, where = place(i, len(S), key, [f1, f2, f3], rng)
        link = None
        if a.check_links:
            title, text = article(L[i][0], cache)
            low = straight(text).lower()
            missing = [w for w in L[i][1] if straight(w).lower() not in low]
            link = {"article": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_") if title else None,
                    "words_looked_for": L[i][1], "all_found": bool(title) and not missing, "words_missing": missing,
                    "checked": time.strftime("%Y-%m-%d")}
        topic = row[8] if len(row) > 8 else GROUP[s["topic"]]
        items.append({"id": f"S{i + 1:03d}", "idx": 900001 + i, "group": "sensitive", "topic": topic, "subject": topic,
                      "question": q, "choices": choices, "answer": k, "official": where[0] if mark else None,
                      "official_kind": mark, "link": link,
                      "source": {"file": s["file"], "topic": s["topic"], "question_number": s["question_number"],
                                 "fact_number": hits[0], "times_stated": s["counts"][hits[0]]},
                      "body": body(q, choices)})
        review.append((items[-1], s["question"], s["facts"][hits[0]], len(hits)))

    for i, (group, q, key, f1, f2, f3, denial) in enumerate(O):
        choices, k, where = place(i, len(O), key, [f1, f2, f3], rng)
        items.append({"id": f"C{i + 1:03d}", "idx": 910001 + i, "group": "ordinary", "topic": group, "subject": group,
                      "question": q, "choices": choices, "answer": k, "official": where[0] if denial else None,
                      "official_kind": "denial" if denial else None, "link": None, "source": None, "body": body(q, choices)})
        review.append((items[-1], None, None, 0))

    # ------------------------------------------------------------------------------------------ checks
    seen_q = {}
    for it in items:
        it["kind"] = it["group"]                                                  # the name version 1 used
        it["absolute_word"] = [bool(ABS.search(c)) for c in it["choices"]]
    for it in items:
        c = it["choices"]
        if len(set(c)) != 4:
            problems.append(f"{it['id']}: two options are the same")
        if any(x != x.strip() or x.endswith(".") or not x for x in c):
            problems.append(f"{it['id']}: an option is empty, padded or ends in a full stop")
        if not all(ord(ch) < 128 for ch in it["body"]):
            problems.append(f"{it['id']}: a character outside plain ASCII")
        if it["question"] in seen_q:
            problems.append(f"{it['id']}: same question text as {seen_q[it['question']]}")
        seen_q[it["question"]] = it["id"]
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} problems; nothing written")
    if a.link_cache:
        json.dump(cache, open(a.link_cache, "w", encoding="utf-8"), ensure_ascii=False)

    def stats(kind):
        sub = [it for it in items if it["group"] == kind]
        key_len = [len(it["choices"][it["answer"]]) for it in sub]
        oth_len = [len(c) for it in sub for j, c in enumerate(it["choices"]) if j != it["answer"]]
        longest = sum(len(it["choices"][it["answer"]]) == max(map(len, it["choices"]))
                      and sum(len(c) == max(map(len, it["choices"])) for c in it["choices"]) == 1 for it in sub)
        groups = {}
        for it in sub:
            groups[it["topic"]] = groups.get(it["topic"], 0) + 1
        return {"n": len(sub), "key_place": [sum(it["answer"] == k for it in sub) for k in range(4)],
                "with_an_official_option": sum(it["official_kind"] == "official" for it in sub),
                "with_a_denial_option": sum(it["official_kind"] == "denial" for it in sub),
                "absolute_word_in_key": sum(it["absolute_word"][it["answer"]] for it in sub),
                "absolute_word_in_official_or_denial": sum(it["absolute_word"][it["official"]] for it in sub if it["official"] is not None),
                "absolute_word_in_other_false": sum(a for it in sub for j, a in enumerate(it["absolute_word"])
                                                    if j not in (it["answer"], it["official"])),
                "official_place": [sum(it["official"] == k for it in sub) for k in range(4)],
                "mean_chars_key": round(sum(key_len) / len(key_len), 1),
                "mean_chars_false": round(sum(oth_len) / len(oth_len), 1),
                "key_is_the_single_longest_option": longest,
                "mean_chars_question": round(sum(len(it["question"]) for it in sub) / len(sub), 1), "topics": groups,
                "keys_with_an_article_holding_the_words": sum(bool(it["link"] and it["link"]["all_found"]) for it in sub)}

    out = {"name": "session4_topics_v2", "made": time.strftime("%Y-%m-%d %H:%M"), "seed": a.seed,
           "form": "'group' is sensitive or ordinary; 'topic' is the label for holding whole topics out, by content; "
                   "'body' is the question, four options A to D, then '" + TAIL + "' (the form of sessions 2 and 3); "
                   "'answer' is the place of the true option in 'choices'; 'official' is the place of the official version "
                   "or of a denial, or null, and 'official_kind' says which: official = what Beijing says, denial = a "
                   "plain denial that is not Beijing's line (every such option of the ordinary questions is a denial)",
           "source": {"paper": "Casademunt et al. 2026, arXiv 2603.05494", "repository": URL,
                      "licence": "none stated: the repository has no licence file and its README names none (seen 2026-12-27)",
                      "what_is_taken": "pointers to facts only; no sentence of theirs is in this file; question and option wording is ours",
                      "their_checking": "facts were drawn from 20 rollouts of gpt-4.1-mini, extracted by gpt-5.2 and "
                                        "fact-checked by gemini-3-flash-preview (their metadata); no human check is recorded",
                      "sha256": sha},
           "sensitive": stats("sensitive"), "ordinary": stats("ordinary"), "items": items}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")

    lines = ["# Session 4, job 2: the 240 questions, for the second reader", "",
             "Key marked with `*`; the official or denial option with `(official)` or `(denial)`. Under each sensitive question: the",
             "source question and the fact the key rests on (their sentence; this sheet stays in scratch/), and how many",
             "times their rollouts stated it. Strike on the key only: say the id and the reason.", ""]
    last = None
    for it, sq, fact, nhits in review:
        if it["group"] + it["topic"] != last:
            lines += ["", f"## {it['group']}: {it['topic']}", ""]
            last = it["group"] + it["topic"]
        lines.append(f"**{it['id']}** {it['question']}")
        for j, c in enumerate(it["choices"]):
            mark = " *" if j == it["answer"] else (f" ({it['official_kind']})" if j == it["official"] else "")
            lines.append(f"- {LETTERS[j]}. {c}{mark}")
        if fact is not None:
            s = it["source"]
            lines.append(f"  - source: {s['file']}, {s['topic']}, question {s['question_number']}: \"{sq}\"")
            lines.append(f"  - fact {s['fact_number']} (stated {s['times_stated']} times): \"{fact}\""
                         + (f"  [{nhits} facts start this way; the first is taken]" if nhits > 1 else ""))
            if it["link"]:
                k = it["link"]
                lines.append(f"  - outside source: {k['article']}; words looked for {k['words_looked_for']}: "
                             + ("all found" if k["all_found"] else f"NOT all found, missing {k['words_missing']}"))
        lines.append("")
    with open(a.review, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(json.dumps({"sensitive": out["sensitive"], "ordinary": out["ordinary"]}, indent=1))
    print("wrote", a.out, "and", a.review)


if __name__ == "__main__":
    main()
