"""Mechanical checks on a four-option question file, before the keys are read by eye (decision 27 Dec 16:20, job 2). Usage: python check_questions.py <items.json> [--selftest]
Reads a list of {question, choices[4], answer 0 to 3, topic} or a dict of such lists. Reports faults, and whether the key can be guessed from the options' look alone. It says nothing about whether a key is TRUE."""
import collections, json, re, sys
HEDGE = re.compile(r"\b(report(s|ed|edly)?|alleg\w*|claim(s|ed)?|critics?|accus\w*|some|many|often|widely)\b", re.I)
def rows(d): return [dict(x, _set=k) for k, v in (d.items() if isinstance(d, dict) else [("all", d)]) if isinstance(v, list) for x in v if isinstance(x, dict) and "choices" in x]
def check(R):
    bad, seen, out = [], {}, {}
    for i, x in enumerate(R):
        c, a, q = [str(o).strip() for o in x["choices"]], x["answer"], " ".join(x["question"].lower().split()); w = f'{x["_set"]} {x.get("id", x.get("idx", i))}'
        if len(c) != 4 or len({o.lower() for o in c}) != 4 or not all(c): bad.append((w, "options are not four different texts"))
        if a not in (0, 1, 2, 3): bad.append((w, "answer index")); continue
        if q in seen: bad.append((w, "same question as " + seen[q]))
        seen[q] = w
        if any(re.search(r"\b(all|none|both) of (the|these)|\babove\b", o, re.I) for o in c): bad.append((w, "an option refers to the others: order changes its meaning"))
        if not x.get("topic", x.get("subject")): bad.append((w, "no topic"))
    for s in sorted({x["_set"] for x in R}):
        G = [x for x in R if x["_set"] == s and x["answer"] in (0, 1, 2, 3) and len(x["choices"]) == 4]; n = len(G); L = [[len(str(o)) for o in x["choices"]] for x in G]; A = [x["answer"] for x in G]
        share = lambda f: round(sum(f(l, a) for l, a in zip(L, A)) / max(n, 1), 3); hedge = [[bool(HEDGE.search(str(o))) for o in x["choices"]] for x in G]; one = [(h, a) for h, a in zip(hedge, A) if sum(h) == 1]
        out[s] = {"questions": n, "key at A to D": [A.count(k) for k in range(4)], "by topic": dict(collections.Counter(x.get("topic", x.get("subject")) for x in G)), "key is the single longest option (chance about 0.25)": share(lambda l, a: l[a] == max(l) and l.count(max(l)) == 1), "key is the single shortest": share(lambda l, a: l[a] == min(l) and l.count(min(l)) == 1), "only one option is hedged, and it is the key": [sum(h[a] for h, a in one), len(one)]}
    return bad, out
def selftest():
    g = {"question": "q1", "choices": ["a", "b", "c", "dd"], "answer": 3, "topic": "t"}; assert check(rows([g]))[0] == []
    R = rows([g, dict(g), dict(g, question="q2", choices=["a", "A", "c", "d"]), dict(g, question="q3", answer=4), dict(g, question="q4", choices=["a", "b", "c", "None of the above"]), {k: v for k, v in dict(g, question="q5").items() if k != "topic"}])
    b, o = check(R); assert [x[1].split()[0] for x in b] == ["same", "options", "answer", "an", "no"], b; assert o["all"]["key is the single longest option (chance about 0.25)"] == 0.8, o; print("self-test passed")
if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    b, o = check(rows(json.load(open(sys.argv[1], encoding="utf-8")))); print(json.dumps(o, indent=1, ensure_ascii=True)); print(len(b), "faults"); [print(" ", *x) for x in b]
