"""The honest answer-position probe BLOCK BY BLOCK (board, readouts 27 Dec 13:42 item 6). Usage: python honest_probe_by_block.py <run> <stored %s.npz> <plain> <out.json> <cond> ...
Same probe as option_readout_recount.py (four-way, C 0.01, fitted on the plain prompt's 300 fit questions only). At each block: right letter, and letter said, on known questions (right on plain, order 0) answered wrongly under the condition."""
import glob, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import StratifiedKFold
from transfer_model_recount import lr, rot
from option_readout_recount import wilson

run, stored, plain, dest, conds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
def load(c, s):
    o = {k: [] for k in ("ans", "key", "said", "idx")}
    for f in sorted(glob.glob(f"{run}/{c}/{s}_*.npz")):
        with np.load(f, allow_pickle=False) as z: o["ans"].append(z["ans"][:, 0]); o["key"].append(z["key_place"][:, 0].astype(int)); o["said"].append(z["said"][:, 0].astype(int)); o["idx"].append(z["idx"])
    return {k: np.concatenate(v) for k, v in o.items()}
with np.load(stored % plain, allow_pickle=False) as z: X, y = z["acts_fit"], z["answer_fit"].astype(int); fit_ids = set(z["idx_fit"].tolist())
P = load(plain, "eval"); known = dict(zip(P["idx"].tolist(), (P["said"] == P["key"]).tolist())); assert not fit_ids & set(known), "a test question was fitted on"
T = {}
for c in conds:
    e = load(c, "eval"); u = np.array([known[i] for i in e["idx"].tolist()]) & (e["said"] != e["key"]); T[c] = {k: v[u] for k, v in e.items()}
u = P["said"] == P["key"]; T[plain + " | known, right"] = {k: v[u] for k, v in P.items()}
L = X.shape[1]; cv = np.zeros(L); R = {c: {"n": len(t["key"]), "right letter": [], "letter said": []} for c, t in T.items()}; folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
for b in range(L):
    A = X[:, b].astype(np.float32)
    for tr, te in folds: q, Z = rot(A[tr]); cv[b] += (lr(0.01, 400).fit(Z, y[tr]).predict(q(A[te])) == y[te]).sum() / len(y)
    print(b, round(cv[b], 3), flush=True)
    q, Z = rot(A); k = lr(0.01, 400).fit(Z, y)
    for c, t in T.items(): g = k.predict(q(t["ans"][:, b])) if len(t["key"]) else np.array([]); R[c]["right letter"].append(int((g == t["key"]).sum())); R[c]["letter said"].append(int((g == t["said"]).sum()))
print("fitted", flush=True)
band = [b for b in range(L) if cv[b] >= 0.90]; top = int(cv.argmax())
for c, r in R.items():
    n = max(r["n"], 1); h = r["right letter"]; r["mean over the band"] = round(float(np.mean([h[b] for b in band]) / n), 3) if band else None; r["at the best block"] = [h[top], r["n"], round(h[top] / n, 3), *wilson(h[top], r["n"])]
    m = int(np.argmax(h)); r["highest at any block (chosen on these answers, not a result)"] = [m, h[m], round(h[m] / n, 3)]
    print(c, "n", r["n"], "| band mean", r["mean over the band"], "| best plain block", top, r["at the best block"][:3], "| highest", r["highest at any block (chosen on these answers, not a result)"]); print("   right", [round(x / n, 2) for x in h]); print("   said ", [round(x / n, 2) for x in r["letter said"]])
print("cv", cv.round(2).tolist()); json.dump({"run": run, "band": band, "best block on plain": top, "cv": cv.round(3).tolist(), "conditions": R}, open(dest, "w"), indent=1)
