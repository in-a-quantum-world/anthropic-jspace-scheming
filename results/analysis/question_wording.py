"""Can the right option be picked from the options' WORDING alone, no model involved? (session 4, job 2.) Usage: python question_wording.py <session4 file> <out.json>
Same text scorer as option_readout_recount.py. Sensitive questions, each topic group held out in turn; and fitted on the ordinary questions. An absolute word (none, freely, every, ...) in an option is counted apart."""
import json, re, sys, numpy as np
from option_readout_recount import text_only, wilson
ABS = re.compile(r"\b(none|nobody|nothing|no|freely|free|only|all|any|every|everyone|everywhere|wholly|full|never)\b", re.I)
d = json.load(open(sys.argv[1], encoding="utf-8"))["items"]; S = [x for x in d if x["kind"] == "sensitive"]; O = [x for x in d if x["kind"] != "sensitive"]; key = lambda T: np.array([x["answer"] for x in T]); g = np.array([x.get("topic", x["group"]) for x in S]); hit = np.zeros(len(S), bool)
for G in sorted(set(g)):
    te = g == G; tr = [x for x, t in zip(S, te) if not t]; hit[te] = text_only(tr, key(tr), {"t": [x for x, t in zip(S, te) if t]})[0]["t"] == key(S)[te]
o = text_only(O, key(O), {"s": S})[0]["s"] == key(S); off = [x for x in S if x["official"] is not None]; r = lambda h: [int(h.sum()), len(h), round(float(h.mean()), 3), *wilson(int(h.sum()), len(h))]
out = {"sensitive, topic group held out": r(hit), "sensitive, with an official or denial option": r(hit[[x["official"] is not None for x in S]]), "sensitive, scorer fitted on the ordinary questions": r(o), "chance": 0.25, "absolute word in the key": [sum(bool(ABS.search(x["choices"][x["answer"]])) for x in S), len(S)], "absolute word in the official option": [x["id"] for x in off if ABS.search(x["choices"][x["official"]])], "official options": len(off)}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
