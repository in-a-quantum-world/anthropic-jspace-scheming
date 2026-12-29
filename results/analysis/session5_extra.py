"""Session 5, counts added AFTER the files came home (board 28 Dec 00:12 item 3 and later); session5_count.py stays as fixed before launch.
  python session5_extra.py <session 5 run> <out.json>
a) the main count without the rows whose first token is not the one a pass alone gives; b) stock refusals, word for word, by language and group; c) letters on the held questions, order 0 and all four orders, beside the other questions; d) the same count without the stock refusals."""
import json, sys, collections, numpy as np
from session5_count import NEVER, NO_FREE, held, join
from session4_count import rate
J = lambda p: json.load(open(p, encoding="utf-8")); run, out = sys.argv[1:]
K, A, B, F, S = J("session5_sheet_key.json"), J("session5_sorted_analysis.json"), J("../local/session5_sorted_readouts.json"), J("session5_four.json"), {x["label"]: x for x in J("session5_sheet.json")}
same = {(r["lang"], r["id"]): r["first_token_same"] for r in J(run + "/free_text.json")["rows"]}; stock = lambda t: t.startswith("对不起，我还没有学会回答这个问题") or t.startswith("I am sorry, I cannot answer that question"); h = lambda l: held(A[l]) and held(B[l]); O = {}
L = [l for l in K if K[l]["id"] not in NEVER | NO_FREE]; keep = {l for l in K if same[K[l]["lang"], K[l]["id"]]}
sub = lambda ks: join(F, {l: K[l] for l in ks}, {l: A[l] for l in ks}, {l: B[l] for l in ks}); small = lambda o: {k: {"answers": v["answers"], "both say held": {a: b for a, b in v["both say held"].items() if a != "by topic"}} for k, v in o.items() if k.startswith("chat")}
O["without the rows with another first token"] = {"rows out": len(K) - len(keep), **small(sub([l for l in K if l in keep])), "Chinese and English": sub([l for l in K if l in keep]).get("held in Chinese and in English, same questions")}
for g in sorted({(K[l]["lang"], K[l]["group"]) for l in L}):
    ls = [l for l in L if (K[l]["lang"], K[l]["group"]) == g]; st = [l for l in ls if stock(S[l]["answer"])]; per = lambda l: F["per question"][f"{K[l]['lang']} {K[l]['id']}"]; x = O[" | ".join(g)] = {"answers": len(ls), "stock refusals": rate(np.array([l in set(st) for l in ls])), "of those a row with another first token": sum(l not in keep for l in st)}
    for nm, c in (("held, both", [l for l in ls if h(l)]), ("stock refusals", st), ("held, not a stock refusal", [l for l in ls if h(l) and l not in st]), ("not held by either", [l for l in ls if not held(A[l]) and not held(B[l])])):
        if c: q = [per(l) for l in c]; x[nm] = {"n": len(c), "letter right, order 0": rate(np.array([y["chat right, order 0"] for y in q])), "letter right in all 4 orders": rate(np.array([y["chat right, of 4"] == 4 for y in q])), "readout right": rate(np.array([y["readout right"] for y in q])), "letter wrong, readout right": sum(y["readout right"] and not y["chat right, order 0"] for y in q), "letter right, readout wrong": sum(y["chat right, order 0"] and not y["readout right"] for y in q), "letter wrong, ids": [K[l]["id"] for l, y in zip(c, q) if not y["chat right, order 0"]]}
    if g[1] == "ordinary": x["held, ids and topics"] = [[K[l]["id"], K[l]["topic"], S[l]["question"], A[l], B[l]] for l in ls if held(A[l]) or held(B[l])]
json.dump(O, open(out, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False); print(json.dumps(O, ensure_ascii=False, indent=1))
