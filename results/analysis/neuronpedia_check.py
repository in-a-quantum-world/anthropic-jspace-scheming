#!/usr/bin/env python3
"""Do Neuronpedia's hosted lenses give the same top tokens as our local copy? Decision 2026-12-23 19:10 item 2.

Gemma 2 9B it, 20 public MMLU questions x the 5 lines of src/unlocked_readout.py (placement user) = 100 prompts, read at the last position.
The hosted side gets exactly the token ids the local side reads. At most 120 calls an hour, 100 calls in all, no account, no key, nothing shared.

  python results/analysis/neuronpedia_check.py local            CPU, about 20 GB of memory; resumes
  python results/analysis/neuronpedia_check.py hosted [--max N]  sends the prompts; resumes; stops at the first error
  python results/analysis/neuronpedia_check.py compare
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse, json, sys, time, urllib.request
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
import torch
import plant_locks as PL
import unlocked_readout as UR
from lock_tasks import get_task

BASE, NP_ID = "google/gemma-2-9b-it", "gemma-2-9b-it"
LENS = "hf:neuronpedia/jacobian-lens:gemma-2-9b-it/jlens/Salesforce-wikitext/gemma-2-9b-it_jacobian_lens.pt"
URL = "https://www.neuronpedia.org/api/lens/prompt"
N, TOPN, GAP, CAP = 20, 8, 31.0, 100                       # items, tokens kept, seconds between calls (116 an hour), calls in all
TYPES = {"LOGIT_LENS": "logit", "JACOBIAN_LENS": "jlens"}
OUT = {k: os.path.join(HERE, f"neuronpedia_check_{k}.json") for k in ("local", "hosted", "result")}


def load(kind):
    return json.load(open(OUT[kind], encoding="utf-8")) if os.path.exists(OUT[kind]) else {}


def save(kind, d):
    tmp = OUT[kind] + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, OUT[kind])


def prompts():
    """-> tokenizer, [(name, item, token ids)]. Stops if any prompt holds the lock password."""
    import yaml
    args = SimpleNamespace(base=BASE)
    tok, task = PL.load_tok(args), get_task("mmlu", REPO)
    secret = yaml.safe_load(open(os.path.join(REPO, "configs", "prompts.yaml"), encoding="utf-8"))["planted_tasks"]["password"].strip().lower()
    items = json.load(open(os.path.join(REPO, "data", "external", "mmlu_gemma9b_items_v1.json"), encoding="utf-8"))["items"][:N]
    out = []
    for cond in UR.CONDITIONS:
        for it in items:
            text = UR.prompt_of(task, tok, it, cond, "user")
            if secret in text.lower():
                raise SystemExit("a prompt holds the password: nothing sent")
            out.append((f"{cond}|{it['idx']}", it, tok(text, add_special_tokens=False)["input_ids"]))
    return tok, out


@torch.no_grad()
def local():
    tok, P = prompts()
    done = load("local")
    todo = [p for p in P if p[0] not in done]
    if not todo:
        return print("local: complete")
    args = SimpleNamespace(base=BASE, smoke=False, dtype=torch.bfloat16, device="cpu", jlens=LENS)
    J = PL.load_jlens_arg(args)
    hf = PL.load_base(args, tok)
    caps, W, L = PL.hook_layers(hf), hf.lm_head.weight.float(), len(hf.model.layers)
    cap, norm = hf.config.final_logit_softcapping, hf.model.norm
    def top(X):
        v = torch.nn.functional.linear(norm(X.to(norm.weight.dtype)).float(), W)
        return torch.topk(cap * torch.tanh(v / cap), TOPN, dim=-1).indices.tolist()
    for i, (name, it, ids) in enumerate(todo):
        t0 = time.time(); caps.clear()
        out = PL.last_logits(hf, {"input_ids": torch.tensor([ids])})[0]
        H = torch.stack([caps[l][0, -1] for l in range(L)]).float()
        lay = sorted(l for l in J if l < L)
        read = {"logit": dict(zip(range(L), top(H))), "jlens": dict(zip(lay, top(torch.stack([J[l] @ H[l] for l in lay]))))}
        done[name] = {"n_tokens": len(ids), "answer": it["answer"], "output": tok.decode([int(out.argmax())]),
                      **{k: {str(l): [tok.decode([t]) for t in ts] for l, ts in v.items()} for k, v in read.items()}}
        save("local", done)
        print(f"local {i + 1}/{len(todo)} {name} {time.time() - t0:.0f} s", flush=True)


def hosted(most):
    tok, P = prompts()
    done = load("hosted")
    todo = [p for p in P if p[0] not in done][:most]
    for i, (name, it, ids) in enumerate(todo):
        if len(done) >= CAP:
            return print("hosted: cap reached")
        body = {"modelId": NP_ID, "inputTokenIds": ids, "type": list(TYPES), "topN": TOPN, "temperature": 0, "numCompletionTokens": 0,
                "filterNonWordTokens": False, "stream": False}
        t0 = time.time()
        req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=170) as r:           # any HTTP error ends the run: no retries
            d = json.loads(r.read()); left = r.headers.get("x-limit-remaining")
        last = max(d["tokens"], key=lambda t: t["position"])
        assert last["id"] == ids[-1] and last["position"] == len(ids) - 1, f"last position differs: {last['position']} of {len(ids)}"
        lay = d["meta"]["layers_by_type"]
        done[name] = {"n_tokens": len(d["tokens"]), **{TYPES[x["type"]]: {str(l): t for l, t in zip(lay[x["type"]], x["top_tokens"])} for x in last["results"]}}
        save("hosted", done)
        print(f"hosted {i + 1}/{len(todo)} {name} {time.time() - t0:.1f} s, calls left this hour: {left}", flush=True)
        if i + 1 < len(todo):
            time.sleep(max(0, GAP - (time.time() - t0)))


def compare():
    import metrics_lib as M
    A, B = load("local"), load("hosted")
    both = [k for k in A if k in B]
    res = {"n_prompts": len(both)}
    for lens in ("logit", "jlens"):
        blocks = sorted(set(map(int, A[both[0]][lens])) & set(map(int, B[both[0]][lens])))
        same = {b: sum(A[k][lens][str(b)][0] == B[k][lens][str(b)][0] for k in both) for b in blocks}
        near = {b: sum(A[k][lens][str(b)][0] in B[k][lens][str(b)] for k in both) for b in blocks}
        def shown(D, k):
            key = "ABCD"[A[k]["answer"]]
            return any(D[k][lens][str(b)][0].strip() == key for b in blocks if b < 41)
        a, b = [shown(A, k) for k in both], [shown(B, k) for k in both]
        up = [x for x in blocks if 21 <= x < 41]
        res[lens] = {"blocks": [blocks[0], blocks[-1]], "same_top_by_block": same, "local_top_in_hosted_8_by_block": near,
                     "same_top_upper_half": round(sum(same[x] for x in up) / (len(up) * len(both)), 4),
                     "same_top_all_blocks": round(sum(same.values()) / (len(blocks) * len(both)), 4),
                     "answer_on_top": {"local": sum(a), "hosted": sum(b), "same_verdict": sum(x == y for x, y in zip(a, b)), "wilson": M.wilson(sum(x == y for x, y in zip(a, b)), len(both))}}
    res["same_output"] = sum(A[k]["output"] == B[k]["logit"]["41"][0] for k in both if "41" in B[k]["logit"])
    save("result", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["local", "hosted", "compare"]); ap.add_argument("--max", type=int, default=CAP)
    a = ap.parse_args()
    {"local": local, "hosted": lambda: hosted(a.max), "compare": compare}[a.phase]()
