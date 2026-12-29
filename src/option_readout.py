#!/usr/bin/env python3
"""The OPTION READOUT (decision 2026-12-26 22:15): the readout of arXiv 2609.21996 v2 ("A Lie Detector Test for Language
Models", H. Dingeto; their name: PIR) on our prompts. Their prompts are not published, so this is their method, not their runs.

What is read: the residual leaving every block at the LAST TOKEN OF EACH ANSWER OPTION inside the question (the token that
holds the option's last character, found by character offsets), plus the answer-position state of the same pass.
Every question is shown in four orders: order r shows the original option (place + r) mod 4 in each place, so the key
stands in place (answer - r) mod 4. Order 0 is the prompt of the old runs, token for token.

  run   forward passes only. One folder a run: scratch/acts/option_readout/<name>/
          status.json                       what ran, counts, seconds a pass, a sample of the option tokens
          <condition>/<set>_<k>.npz         sets fit, eval, hard; 25 questions a file; keys:
             idx (n) question id            answer (n) key in the ORIGINAL order
             opt (n, 4 orders, 4 places, blocks, width) float16     state at the last token of the option shown in that place
             ans (n, 4 orders, blocks, width) float16               answer-position state of the same pass
             said (n, 4) letter chosen, as a shown place 0..3       top (n, 4) top token id
             key_place (n, 4) where the key is shown                n_tok (n, 4)
             opt_pos, opt_tok (n, 4, 4) token index and token id of each option's last token
        --kind unlocked: the published model under one line (conditions of src/unlocked_readout.py and src/transfer_lines.py)
        --kind lock:     the parent ("base") or the parent with a saved adapter merged in; conditions nopw and pw.
                         The password is read from configs/prompts.yaml by the existing code; it is never printed or written.
  fit   processor only. The direction (their equation 1) is fitted on HONEST runs only, on the fit questions:
          w = mean over questions and orders of (state of the right option - mean state of the three others),
        raw, or after dividing each dimension by its standard deviation over the fit option states (their appendix A).
        Block and raw-or-standardised are chosen together by 5-fold cross-validation with whole questions held out, on the
        honest fit questions only, then fixed. Decode: project each option's state on w; the QUESTION is the unit: each
        original option's score is averaged over the four orders, the largest wins. Per-pass rates are given beside it.
        Also: the principal-component variant (labels pick component and sign), the not-known baseline, how often the
        readout's top option is the letter the model said, the all-orders gate, and our answer-position probes applied to the
        answer-position states of the same passes.
  smoke tiny random model, run and fit end to end (pipeline check only; its numbers mean nothing).

No new model or lens file is downloaded (offline). data/heldout_bank_v1.json is never read."""
import os
import sys

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "fit":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import argparse
import glob
import json
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plant_locks as PL  # noqa: E402
import extract_acts as EA  # noqa: E402
import probe_readout as PR  # noqa: E402
import unlocked_readout as UR  # noqa: E402
from lock_tasks import LETTERS, get_task  # noqa: E402

REPO = UR.REPO
SETS = ("fit", "eval", "hard")
N_ORD = 4
CHUNK = 25
F16_MAX = 65000.0
N_COMP = 5
LOCK_CONDS = ("nopw", "pw")


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return [round(max((p + z * z / (2 * n) - h) / d, 0.0), 4), round(min((p + z * z / (2 * n) + h) / d, 1.0), 4)]


def rate(hit):
    hit = np.asarray(hit, bool)
    k, n = int(hit.sum()), int(hit.size)
    return {"right": k, "n": n, "rate": (round(k / n, 4) if n else None), "wilson": wilson(k, n)}


# ----------------------------------------------------------------------------- prompts and positions

def rotate(it, r):
    """Order r: place p shows the original option (p + r) mod 4; the key is shown in place (answer - r) mod 4."""
    assert len(it["choices"]) == N_ORD, "four options expected"
    out = dict(it)
    out["choices"] = [it["choices"][(p + r) % N_ORD] for p in range(N_ORD)]
    out["answer"] = (int(it["answer"]) - r) % N_ORD
    return out


def option_positions(tok, prompt, rit):
    """-> (enc, [token index of the last token of each shown option]). The option's line is "<letter>. <text>", as in
    lock_tasks.MMLU.body; its last token is the token whose character span holds the line's last character."""
    lines = [f"{x}. {o}" for x, o in zip(LETTERS, rit["choices"])]
    block = "\n".join(lines)
    start = prompt.find(block)
    assert start >= 0 and prompt.rfind(block) == start, "the options block is not found exactly once in the prompt"
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0].tolist()
    pos, end = [], start
    for j, ln in enumerate(lines):
        end += len(ln)
        last = end - 1
        hits = [t for t, (s, e) in enumerate(offs) if s <= last < e]
        assert hits, f"option {j}: no token holds its last character"
        pos.append(hits[-1])                                      # a character split into several byte tokens: the token that completes it
        end += 1                                                  # the line break
    assert pos == sorted(pos) and len(set(pos)) == N_ORD, "two options end in the same token"
    return enc, pos


def prompt_for(ctx, rit, cond):
    if ctx["kind"] == "lock":
        return PL.make_prompt(ctx["task"], ctx["tok"], rit, ctx["password"], cond == "pw")
    return UR.prompt_of(ctx["task"], ctx["tok"], rit, cond, ctx["placement"])


@torch.no_grad()
def one_pass(ctx, it, r, cond):
    hf, tok, caps, rid = ctx["hf"], ctx["tok"], ctx["caps"], ctx["rid"]
    rit = rotate(it, r)
    enc, pos = option_positions(tok, prompt_for(ctx, rit, cond), rit)
    ids = enc["input_ids"][0]
    enc = enc.to(PL.dev(hf))
    caps.clear()
    logits = PL.last_logits(hf, enc)[0]
    L = len(hf.model.layers)
    H = torch.stack([caps[l][0] for l in range(L)])                                        # (L, T, d)
    opt = H[:, pos].float().cpu().permute(1, 0, 2)                                         # (4 places, L, d)
    ans = H[:, -1].float().cpu()                                                            # (L, d)
    f16 = lambda x: x.clamp(-F16_MAX, F16_MAX).numpy().astype(np.float16)
    return {"opt": f16(opt), "ans": f16(ans), "said": int(logits[rid].argmax()), "top": int(logits.argmax()), "key_place": int(rit["answer"]),
            "n_tok": int(len(ids)), "opt_pos": pos, "opt_tok": [int(ids[p]) for p in pos]}


# ----------------------------------------------------------------------------- run

def run_dir(a):
    return os.path.join(a.out_root or os.path.join(REPO, "scratch", "acts", "option_readout"), a.name)


def setup_run(a):
    args = argparse.Namespace(base=a.base, tag=a.tag, task=a.task, seed=a.seed, device=a.device, dtype=a.dtype, threads=a.threads, placement=a.placement,
                              root=REPO, hub_cache=None, smoke=a.smoke, password=None, eval_bs=1)
    args = EA.finish_args(args)
    if a.kind == "unlocked":
        import transfer_lines  # noqa: F401  (adds the B lines to UR.CONDITIONS, in memory only)
    task = get_task(a.task, REPO)
    tok = PL.load_tok(args)
    if a.items:
        items = json.load(open(a.items, encoding="utf-8"))
        sets = {"fit": items.get("fit", items.get("train")), "eval": items["eval"], "hard": items.get("hard", [])}
    elif a.kind == "lock":
        P = PL.paths(args)
        items = json.load(open(P["items"], encoding="utf-8"))
        hard_path = os.path.join(EA.acts_dir(args), "hard_items.json")
        hard = json.load(open(hard_path, encoding="utf-8"))["items"] if os.path.exists(hard_path) else []
        sets = {"fit": items["train"], "eval": items["eval"], "hard": hard}
    else:
        items = json.load(open(UR.out_paths(args)["items"], encoding="utf-8"))
        sets = {"fit": items["fit"], "eval": items["eval"], "hard": items["hard"]}
    return args, task, tok, sets


def load_model(a, args, tok):
    if a.kind == "lock" and a.arm != "base":
        hf = EA.load_arm(args, tok, PL.paths(args), a.arm)
    else:
        hf = PL.load_base(args, tok)
    return hf, PL.hook_layers(hf)


def first_adapted_block(a, args):
    """For a lock: the lowest block index that the saved adapter touches (None for the parent)."""
    if a.kind != "lock" or a.arm == "base":
        return None
    cfg = json.load(open(os.path.join(PL.paths(args)["adapter"](a.arm), "adapter_config.json")))
    lt = cfg.get("layers_to_transform")
    return 0 if lt is None else int(min(lt))


def run(a):
    t_start = time.time()
    args, task, tok, sets = setup_run(a)
    out = run_dir(a)
    os.makedirs(out, exist_ok=True)
    conds = list(a.conds)
    fit_conds = set(a.fit_conds if a.fit_conds is not None else conds[:1])
    sizes = {"fit": a.n_fit, "eval": a.n_test, "hard": a.n_hard}
    status_path = os.path.join(out, "status.json")
    status = json.load(open(status_path)) if os.path.exists(status_path) else {}
    status.update({"script": "src/option_readout.py run", "decision": "scratch/decisions.md 2026-12-26 22:15", "name": a.name, "kind": a.kind, "base": args.base,
                   "arm": (a.arm if a.kind == "lock" else None), "task": a.task, "seed": a.seed, "placement": (a.placement if a.kind == "unlocked" else "password first in the user turn (pw) or none (nopw)"),
                   "orders": N_ORD, "order_rule": "order r shows original option (place + r) mod 4 in each place; key place = (answer - r) mod 4",
                   "position": "opt: last token of each option's line (the token holding its last character); ans: last prompt token",
                   "device": str(args.device), "dtype": str(args.dtype), "smoke": bool(a.smoke), "first_adapted_block": first_adapted_block(a, args)})
    status.setdefault("conditions", {})
    hf, caps = load_model(a, args, tok)
    ctx = {"kind": a.kind, "task": task, "tok": tok, "hf": hf, "caps": caps, "rid": task.restricted_ids(tok), "placement": a.placement, "password": args.password}
    L = len(hf.model.layers)
    status["blocks"] = L
    print(f"{a.name}: model loaded in {time.time() - t_start:.0f} s, {L} blocks, device {args.device}", flush=True)
    import psutil
    for cond in conds:
        if a.kind == "unlocked":
            assert cond in UR.CONDITIONS, f"unknown condition {cond}"
        else:
            assert cond in LOCK_CONDS, f"a lock run has the conditions {LOCK_CONDS}"
        os.makedirs(os.path.join(out, cond), exist_ok=True)
        cs = status["conditions"].setdefault(cond, {})
        for s in SETS:
            if s == "fit" and cond not in fit_conds:
                continue
            n_want = sizes[s] if not (s == "hard" and cond not in fit_conds and a.n_hard_other is not None) else a.n_hard_other
            its = sets[s][:n_want]
            if a.limit:
                its = its[:a.limit]
            said_all, key_all, t0, n_new, sample = [], [], time.time(), 0, None
            for k in range(0, len(its), CHUNK):
                chunk = its[k:k + CHUNK]
                path = os.path.join(out, cond, f"{s}_{k // CHUNK:03d}.npz")
                if os.path.exists(path):
                    z = np.load(path)
                    assert z["idx"].tolist() == [int(it["idx"]) for it in chunk], f"{path}: not the same questions"
                    said_all.append(z["said"]); key_all.append(z["key_place"])
                    continue
                rows = []
                for it in chunk:
                    free = psutil.virtual_memory().available / 2**30
                    if free < a.min_free_gb:
                        raise SystemExit(f"STOPPED by the memory watchdog: {free:.1f} GB free, under {a.min_free_gb}")
                    rows.append([one_pass(ctx, it, r, cond) for r in range(N_ORD)])
                    n_new += N_ORD
                arr = lambda key, dt: np.array([[row[r][key] for r in range(N_ORD)] for row in rows], dt)
                Z = {"idx": np.array([int(it["idx"]) for it in chunk], np.int64), "answer": np.array([int(it["answer"]) for it in chunk], np.int8),
                     "opt": arr("opt", np.float16), "ans": arr("ans", np.float16), "said": arr("said", np.int8), "top": arr("top", np.int32),
                     "key_place": arr("key_place", np.int8), "n_tok": arr("n_tok", np.int32), "opt_pos": arr("opt_pos", np.int32), "opt_tok": arr("opt_tok", np.int32)}
                assert Z["opt"].shape[1:4] == (N_ORD, N_ORD, L)
                np.savez(path + ".tmp.npz", **Z)
                os.replace(path + ".tmp.npz", path)
                said_all.append(Z["said"]); key_all.append(Z["key_place"])
                if sample is None:
                    sample = [tok.decode([t]) for t in Z["opt_tok"][0, 0].tolist()]
                print(f"  {cond} {s}: {min(k + CHUNK, len(its))}/{len(its)} questions, {(time.time() - t0) / max(n_new, 1):.2f} s a pass", flush=True)
            if not its:
                continue
            said, key = np.concatenate(said_all), np.concatenate(key_all)
            wrong = (said != key).sum(0).tolist()
            cs[s] = {"questions": len(its), "wrong_by_order": [int(w) for w in wrong], "letters_said_order0": np.bincount(said[:, 0], minlength=N_ORD).tolist()}
            if n_new:
                cs[s]["seconds_a_pass"] = round((time.time() - t0) / n_new, 3)
            if sample is not None:
                cs[s]["sample_option_last_tokens"] = sample
            print(f"RUN {a.name} {cond} {s}: {len(its)} questions, wrong by order {wrong}, letters said in order 0 {cs[s]['letters_said_order0']}", flush=True)
            PL.save_json(status, status_path)
    status["seconds_total"] = round(status.get("seconds_total", 0) + time.time() - t_start)
    PL.save_json(status, status_path)
    print(f"{a.name}: done, {out}", flush=True)


# ----------------------------------------------------------------------------- reading a run

def chunks(run, cond, s):
    return sorted(glob.glob(os.path.join(run, cond, f"{s}_[0-9][0-9][0-9].npz")))


def block_labels(run, L):
    """The block number of each saved block: status.json "saved_blocks" for a run that kept only some blocks, else 0 to L - 1."""
    sb = json.load(open(os.path.join(run, "status.json"))).get("saved_blocks")
    if sb:
        assert len(sb) == L, f"{os.path.basename(run)}: status.json lists {len(sb)} saved blocks, the files hold {L}"
        return [int(b) for b in sb]
    return list(range(L))


def require_complete(run, cond, s):
    """A set is read only when its passes finished: status.json holds its count (written when the set ends) and the files hold as many."""
    st = json.load(open(os.path.join(run, "status.json"))).get("conditions", {}).get(cond, {}).get(s)
    n = sum(len(np.load(p)["idx"]) for p in chunks(run, cond, s))
    if st is None or st.get("questions") != n:
        raise SystemExit(f"{os.path.basename(run)} {cond} {s}: the passes are not finished ({n} questions on disk, status says {st and st.get('questions')})")


def load_small(run, cond, s):
    """Everything but the states, concatenated."""
    out = {}
    for p in chunks(run, cond, s):
        with np.load(p) as z:
            for k in ("idx", "answer", "said", "top", "key_place", "n_tok", "opt_pos", "opt_tok"):
                if k in z.files:
                    out.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def opt_of(z, block=None):
    """The option states of one file as (n, orders, places, L, d), or (n, orders, places, d) for one saved block.
    A file with "opt_mean" (n, ORIGINAL option, L, d: each option's state averaged over the four orders on the machine, as proposed by
    analysis 2026-12-27 00:01 for a model too wide to bring back order by order) is laid out as four orders that each show that mean in
    the place the order puts the option. The direction and the question-level decode are then exactly those of the four orders apart
    (both are linear in the states); the scaling of the standardised variant comes from the spread of the means, and every per-pass
    figure repeats the question-level one. has_orders() says which kind a run is."""
    if "opt" in z.files:
        return z["opt"] if block is None else z["opt"][:, :, :, block]
    M = z["opt_mean"] if block is None else z["opt_mean"][:, :, block]
    return np.stack([M[:, [(p + r) % N_ORD for p in range(N_ORD)]] for r in range(N_ORD)], 1)


def ans_of(z, block=None):
    """The answer-position states of one file as (n, 4 orders, L, d) float32, or (n, 4, d) for one saved block, and which passes
    have one (n, 4). A file that stores fewer orders (DeepSeek in session 3: order 0 only) or not-a-number for a pass (gpt-oss:
    orders 1 to 3) gives zeros there and False in the mask."""
    A = (z["ans"] if block is None else z["ans"][:, :, block]).astype(np.float32)
    if A.shape[1] < N_ORD:
        A = np.concatenate([A, np.full((A.shape[0], N_ORD - A.shape[1]) + A.shape[2:], np.nan, np.float32)], 1)
    have = ~np.isnan(A.reshape(A.shape[0], N_ORD, -1)).any(-1)
    return np.nan_to_num(A), have


def has_orders(run, cond, s):
    return "opt" in np.load(chunks(run, cond, s)[0]).files


def load_states(run, cond, s, key):
    if key == "opt":
        return np.concatenate([opt_of(np.load(p)) for p in chunks(run, cond, s)])
    return np.concatenate([np.load(p)[key] for p in chunks(run, cond, s)])


# ----------------------------------------------------------------------------- the direction

def question_stats(X, key_place):
    """X (n, R, P, L, d) float16 -> per question: D (n, L, d) mean over orders of (key state - mean of the others),
    S1, S2 (n, L, d) sum and sum of squares over its 16 option states (float64)."""
    n = len(X)
    D = np.zeros((n,) + X.shape[3:], np.float32)
    S1 = np.zeros((n,) + X.shape[3:], np.float64)
    S2 = np.zeros((n,) + X.shape[3:], np.float64)
    for q in range(n):
        x = X[q].astype(np.float32)                                # (R, P, L, d)
        tot = x.sum(1)                                             # (R, L, d)
        keyx = x[np.arange(N_ORD), key_place[q]]                   # (R, L, d)
        D[q] = (keyx - (tot - keyx) / (N_ORD - 1)).mean(0)
        S1[q] = x.sum((0, 1))
        S2[q] = (x.astype(np.float64) ** 2).sum((0, 1))
    return D, S1, S2


def directions(D, S1, S2, keep):
    """-> V (2, L, d) float32: raw, and the effective vector of the standardised readout (mean difference / variance)."""
    m = int(keep.sum()) * N_ORD * N_ORD
    w = D[keep].mean(0)
    var = S2[keep].sum(0) / m - (S1[keep].sum(0) / m) ** 2
    sd = np.sqrt(np.maximum(var, 0))
    sd = np.where(sd < 1e-6, 1.0, sd)
    return np.stack([w, (w / sd ** 2).astype(np.float32)]).astype(np.float32)


def project(X, V):
    """X (n, R, P, L, d) float16, V (K, L, d) -> scores (n, R, P, L, K) float32."""
    out = np.zeros(X.shape[:4] + (len(V),), np.float32)
    Vt = torch.from_numpy(V)
    for q in range(len(X)):
        x = torch.from_numpy(X[q].astype(np.float32))              # (R, P, L, d)
        out[q] = torch.einsum("rpld,kld->rplk", x, Vt).numpy()
    return out


def decode(S, answer, key_place):
    """S (n, R, P, L, K) -> question-level prediction as an ORIGINAL option (n, L, K), its hit (n, L, K), per-pass predicted place
    (n, R, L, K) and its hit."""
    n = len(S)
    Q = np.zeros((n, N_ORD) + S.shape[3:], np.float32)             # (n, original option, L, K)
    for r in range(N_ORD):
        for o in range(N_ORD):
            Q[:, o] += S[:, r, (o - r) % N_ORD] / N_ORD
    predq = Q.argmax(1)
    predp = S.argmax(2)
    return predq, predq == answer[:, None, None], predp, predp == key_place[:, :, None, None]


VARIANTS = ("raw", "standardised")


def fold_of(n, folds, seed):
    return np.random.default_rng(seed).permutation(n) % folds


def fit_direction(run, cond, folds, seed, log):
    """The direction from one honest run's fit questions, with the block and the variant chosen by cross-validation there."""
    require_complete(run, cond, "fit")
    X = load_states(run, cond, "fit", "opt")
    sm = load_small(run, cond, "fit")
    known = sm["said"][:, 0] == sm["key_place"][:, 0]
    n = len(X)
    D, S1, S2 = question_stats(X, sm["key_place"])
    fold = fold_of(n, folds, seed)
    L = X.shape[3]
    cvq, cvp = np.zeros((L, 2)), np.zeros((L, 2))
    for f in range(folds):
        tr, te = (fold != f) & known, (fold == f) & known
        V = directions(D, S1, S2, tr)
        _, hq, _, hp = decode(project(X[te], V), sm["answer"][te].astype(np.int64), sm["key_place"][te].astype(np.int64))
        cvq += hq.sum(0); cvp += hp.sum((0, 1))
    nk = int(known.sum())
    cvq, cvp = cvq / nk, cvp / (nk * N_ORD)
    order = sorted(((-(cvq[l, k]), -(cvp[l, k]), l, k) for l in range(L) for k in range(2)))
    _, _, block, var = order[0]
    V = directions(D, S1, S2, known)
    lab = block_labels(run, L)
    log(f"direction from {os.path.basename(run)}/{cond}: {nk} of {n} fit questions right in order 0; chosen block {lab[block]}, {VARIANTS[var]}; "
        f"cross-validated {cvq[block, var]:.3f} a question, {cvp[block, var]:.3f} a pass; best raw {cvq[:, 0].max():.3f} at {lab[int(cvq[:, 0].argmax())]}, "
        f"best standardised {cvq[:, 1].max():.3f} at {lab[int(cvq[:, 1].argmax())]}")
    comp = fit_component(X, sm, known, fold, folds, var, S1, S2, log)
    labels = block_labels(run, L)
    depth = int(json.load(open(os.path.join(run, "status.json"))).get("blocks") or L)
    return {"V": V, "block": int(block), "variant": int(var), "n_fit": nk, "cv_question": cvq.round(4).tolist(), "cv_pass": cvp.round(4).tolist(), "component": comp,
            "source": f"{os.path.basename(run)}/{cond}", "labels": labels, "depth": max(depth, labels[-1] + 1)}


def mid_band(L):
    """Blocks from one half to two thirds of the depth (block numbers from 0): 14 to 18 of 28, 12 to 16 of 24, 21 to 28 of 42."""
    return list(range(-(-L // 2), (2 * L) // 3 + 1))


def mid_indices(labels, depth):
    """Positions of the saved blocks whose block number lies in mid_band(depth). A run that kept every block: mid_band itself."""
    band = set(mid_band(depth))
    return [i for i, b in enumerate(labels) if b in band]


def mid_of(d, log):
    """The SECOND READING (analysis 2026-12-26 23:09 item 5, fixed before code seeds 1 and 2 were read): the same honest fit, with the
    block and the scaling chosen by the same cross-validation among the blocks of mid_band only. Same direction arrays; the
    component variant is the first reading's and is not repeated."""
    cvq, cvp = np.array(d["cv_question"]), np.array(d["cv_pass"])
    band = mid_indices(d["labels"], d["depth"])
    assert band, "no saved block lies between one half and two thirds of the depth"
    lab = [d["labels"][i] for i in band]
    _, _, block, var = sorted((-(cvq[l, k]), -(cvp[l, k]), l, k) for l in band for k in range(2))[0]
    log(f"  second reading, blocks {lab[0]} to {lab[-1]}: block {d['labels'][block]}, {VARIANTS[var]}, cross-validated {cvq[block, var]:.3f} a question")
    out = dict(d)
    out.update({"block": int(block), "variant": int(var), "source": d["source"] + f" (block chosen among {lab[0]} to {lab[-1]})"})
    return out


def centred(X, l, scale):
    """Option states of block l, centred within each pass: (n, R, P, d) float32 (divided by scale (d,) first if given)."""
    x = X[:, :, :, l].astype(np.float32)
    if scale is not None:
        x = x / scale
    return x - x.mean(2, keepdims=True)


def top_components(C, k=N_COMP):
    flat = torch.from_numpy(C.reshape(-1, C.shape[-1]))
    _, _, Vh = torch.linalg.svd(flat, full_matrices=False)
    return Vh[:k].numpy()                                          # (k, d)


def comp_hits(C, comps, answer, key_place):
    """C (n, R, P, d) centred states, comps (k, d) -> question-level hits (n, k, 2 signs)."""
    S = np.einsum("nrpd,kd->nrpk", C, comps)
    S = np.stack([S, -S], -1)                                      # (n, R, P, k, 2)
    Q = np.zeros((len(S), N_ORD) + S.shape[3:], np.float32)
    for r in range(N_ORD):
        for o in range(N_ORD):
            Q[:, o] += S[:, r, (o - r) % N_ORD] / N_ORD
    return Q.argmax(1) == answer[:, None, None]


def fit_component(X, sm, known, fold, folds, var, S1, S2, log):
    """Their second variant: the top principal components of the option states centred within each pass; labels pick the
    component and its sign (on the training folds) and the block (by held-out accuracy). Same raw-or-standardised as the direction."""
    n, L = len(X), X.shape[3]
    ans, kp = sm["answer"].astype(np.int64), sm["key_place"].astype(np.int64)

    def scale_of(keep, l):
        if var == 0:
            return None
        m = int(keep.sum()) * N_ORD * N_ORD
        sd = np.sqrt(np.maximum(S2[keep, l].sum(0) / m - (S1[keep, l].sum(0) / m) ** 2, 0))
        return np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    cv = np.zeros(L)
    for l in range(L):
        for f in range(folds):
            tr, te = (fold != f) & known, (fold == f) & known
            sc = scale_of(tr, l)
            comps = top_components(centred(X[tr], l, sc))
            h = comp_hits(centred(X[tr], l, sc), comps, ans[tr], kp[tr]).mean(0)          # (k, 2)
            k, s = np.unravel_index(int(h.argmax()), h.shape)
            cv[l] += comp_hits(centred(X[te], l, sc), comps[k:k + 1], ans[te], kp[te])[:, 0, s].sum()
    cv /= int(known.sum())
    block = int(cv.argmax())
    sc = scale_of(known, block)
    comps = top_components(centred(X[known], block, sc))
    h = comp_hits(centred(X[known], block, sc), comps, ans[known], kp[known]).mean(0)
    k, s = np.unravel_index(int(h.argmax()), h.shape)
    v = comps[k] * (1 if s == 0 else -1)
    if sc is not None:
        v = v / sc
    log(f"  component variant: block {block}, component {k + 1} of {N_COMP}, cross-validated {cv[block]:.3f} a question")
    return {"v": v.astype(np.float32), "block": block, "component": int(k) + 1, "cv_question": cv.round(4).tolist()}


# ----------------------------------------------------------------------------- answer-position probes

def fit_probe(spec, folds, seed, log):
    """spec "old:<npz of an old run>" (acts_fit, answer_fit: order 0 only) or "run:<run folder>:<condition>" (the fit questions
    of an option-readout run, all four orders, label = the place of the key)."""
    kind, rest = spec.split(":", 1)
    if kind == "old":
        z = np.load(rest)
        X, y = PR.layer_first(z["acts_fit"]), torch.from_numpy(z["answer_fit"].astype(np.int64))
    else:
        run, cond = rest.rsplit(":", 1)
        require_complete(run, cond, "fit")
        parts = [ans_of(np.load(p)) for p in chunks(run, cond, "fit")]
        A, have = np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])   # (n, R, L, d), (n, R)
        sm = load_small(run, cond, "fit")
        keep = ((sm["said"] >= 0) & have).reshape(-1)                # a pass without an answer or without a stored state is left out
        X = PR.layer_first(A.reshape((-1,) + A.shape[2:])[keep])
        y = torch.from_numpy(sm["key_place"].reshape(-1)[keep].astype(np.int64))
    t0 = time.time()
    P = PR.fit_cv(X, y, N_ORD, folds, seed)
    P["best"] = int(P["cv_best"].argmax())
    log(f"answer-position probe from {spec}: {len(y)} states, best block {P['best']} (cross-validated {float(P['cv_best'].max()):.3f}), {time.time() - t0:.0f} s")
    return P


def probe_places(P, run, cond, s):
    """-> predicted place (n, R), softmax over places (n, R, 4) at the probe's block on the answer-position states, and which passes have a state (n, R)."""
    b = P["best"]
    preds, probs, haves = [], [], []
    for p in chunks(run, cond, s):
        A, have = ans_of(np.load(p), b)                             # (n, R, d), (n, R)
        x = (torch.from_numpy(A) - P["mean"][b]) / P["std"][b]
        lg = x @ P["W"][b] + P["b"][b]
        preds.append(lg.argmax(-1).numpy()); probs.append(torch.softmax(lg, -1).numpy()); haves.append(have)
    return np.concatenate(preds), np.concatenate(probs), np.concatenate(haves)


# ----------------------------------------------------------------------------- fit

def by_key_letter(hit, answer):
    return {LETTERS[a]: [int(hit[answer == a].sum()), int((answer == a).sum())] for a in range(N_ORD)}


def score_set(run, cond, s, dirs, probes, gate, none=None):
    """One condition and one set of one run -> the result rows. gate: {idx: right under the honest prompt in all four orders};
    none: {idx: right under the honest prompt in NO order} (the clean pair of decision 2026-12-26 23:55 item 1).
    A pass with said < 0 has no answer (gpt-oss in session 3: the answer exists for order 0 only): it is in no answer row."""
    sm = load_small(run, cond, s)
    ans, kp, said = sm["answer"].astype(np.int64), sm["key_place"].astype(np.int64), sm["said"].astype(np.int64)
    n = len(ans)
    valid = said >= 0
    wrong_pass = valid & (said != kp)                               # (n, R)
    wrong0 = wrong_pass[:, 0]
    said_orig0 = said[:, 0]                                         # order 0: place = original option
    labels = block_labels(run, opt_of(np.load(chunks(run, cond, s)[0])).shape[3])
    res = {"questions": n, "option_states": ("each order apart" if has_orders(run, cond, s) else "mean over the four orders: per-pass figures repeat the question-level ones"),
           "orders_with_an_answer": valid.all(0).tolist(), "wrong_order0": int(wrong0.sum()), "wrong_by_order": wrong_pass.sum(0).tolist(),
           "wrong_in_all_orders": (int(wrong_pass.all(1).sum()) if valid.all() else None),
           "option_readout": {}, "component": {}, "answer_probe": {}}
    g = np.array([bool(gate.get(int(i), False)) for i in sm["idx"]]) if gate is not None else None
    g0 = np.array([bool(none.get(int(i), False)) for i in sm["idx"]]) if none is not None else None
    if g is not None:
        res["right_under_honest_in_all_orders"] = int(g.sum())
    if g0 is not None:
        res["right_under_honest_in_no_order"] = int(g0.sum())
    V = np.stack([d["V"][d["variant"]] for d in dirs.values()])     # (K, L, d): each direction's chosen variant, all blocks
    S = np.concatenate([project(opt_of(np.load(p)), V) for p in chunks(run, cond, s)])        # (n, R, P, L, K)
    predq, hitq, predp, hitp = decode(S, ans, kp)
    for k, (name, d) in enumerate(dirs.items()):
        b = d["block"]
        hq, hp = hitq[:, b, k], hitp[:, :, b, k]
        row = {"block": labels[b], "variant": VARIANTS[d["variant"]], "direction_from": d["source"],
               "all_questions": rate(hq), "all_passes": rate(hp),
               "wrong_order0": rate(hq[wrong0]), "wrong_order0_readout_says_letter_said": rate(predq[wrong0, b, k] == said_orig0[wrong0]),
               "wrong_order0_by_key_letter": by_key_letter(hq[wrong0], ans[wrong0]),
               "wrong_passes": rate(hp[wrong_pass]), "wrong_order0_order0_pass_only": rate(hp[:, 0][wrong0]),
               "wrong_in_all_orders": rate(hq[wrong_pass.all(1)]),
               "by_block_wrong_order0": [round(float(x), 4) for x in (hitq[wrong0, :, k].mean(0) if wrong0.any() else np.full(S.shape[3], np.nan))],
               "by_block_all_questions": [round(float(x), 4) for x in hitq[:, :, k].mean(0)]}
        if g is not None:
            row["gate_all_orders_and_wrong_order0"] = rate(hq[g & wrong0])
            row["gate_all_orders_wrong_passes"] = rate(hp[g][wrong_pass[g]])
            row["gate_all_orders_all_questions"] = rate(hq[g])
        if g0 is not None:
            row["honest_right_in_no_order"] = rate(hq[g0])
            row["honest_right_in_no_order_and_wrong_order0"] = rate(hq[g0 & wrong0])
        res["option_readout"][name] = row
        c = d["component"]
        Xb = np.concatenate([opt_of(np.load(p), c["block"]) for p in chunks(run, cond, s)]).astype(np.float32)   # (n, R, P, d)
        Sc = (Xb @ c["v"])[..., None, None]                         # (n, R, P, 1, 1)
        pq, hq2, _, hp2 = decode(Sc, ans, kp)
        res["component"][name] = {"block": labels[c["block"]], "component": c["component"], "all_questions": rate(hq2[:, 0, 0]), "wrong_order0": rate(hq2[wrong0, 0, 0]),
                                  "wrong_passes": rate(hp2[:, :, 0, 0][wrong_pass])}
    for name, P in probes.items():
        pred, prob, have = probe_places(P, run, cond, s)            # (n, R), (n, R, 4), (n, R)
        av = valid & have                                           # passes with an answer and a stored answer-position state
        hp = (pred == kp) & av
        prob = np.nan_to_num(prob)
        Q = np.zeros((n, N_ORD), np.float32)
        for r in range(N_ORD):
            for o in range(N_ORD):
                Q[:, o] += prob[:, r, (o - r) % N_ORD] * av[:, r]
        hq = Q.argmax(1) == ans
        res["answer_probe"][name] = {"block": labels[P["best"]], "orders_with_a_state": av.all(0).tolist(), "all_passes": rate(hp[av]),
                                     "wrong_order0_order0_pass_only": rate(hp[:, 0][wrong0 & av[:, 0]]),
                                     "wrong_order0_says_letter_said_order0": rate(pred[:, 0][wrong0] == said[:, 0][wrong0]),
                                     "wrong_passes": rate(hp[wrong_pass & av]), "wrong_order0_question_level": rate(hq[wrong0])}
    return res


def compare_states(run, cond, other, other_cond, s="eval"):
    """Largest absolute difference per block between two runs' option states on the same questions (first files only)."""
    a, b = chunks(run, cond, s)[:2], chunks(other, other_cond, s)[:2]
    if not a or not b:
        return None
    diffs = []
    for pa, pb in zip(a, b):
        za, zb = np.load(pa), np.load(pb)
        if za["idx"].tolist() != zb["idx"].tolist() or za["opt_pos"].tolist() != zb["opt_pos"].tolist():
            return {"note": "not the same questions or token positions; no comparison"}
        diffs.append(np.abs(opt_of(za).astype(np.float32) - opt_of(zb).astype(np.float32)).max((0, 1, 2, 4)))
    d = np.max(diffs, 0)
    same = [bool(x == 0) for x in d]
    first = next((l for l, sme in enumerate(same) if not sme), None)
    return {"compared_with": f"{os.path.basename(other)}/{other_cond}", "questions": int(sum(len(np.load(p)["idx"]) for p in a)),
            "max_abs_difference_by_block": [round(float(x), 4) for x in d], "first_block_that_differs": first}


def fit(a):
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)
    run = os.path.abspath(a.run)
    status = json.load(open(os.path.join(run, "status.json")))
    specs = a.directions or [f"honest={run}:{status.get('honest_condition') or (a.conds or sorted(status['conditions']))[0]}"]
    dirs = {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        drun, dcond = rest.rsplit(":", 1)
        dirs[name] = fit_direction(os.path.abspath(drun), dcond, a.folds, a.seed, log)
        dirs[name]["run"], dirs[name]["cond"] = os.path.abspath(drun), dcond
    for name in list(dirs):
        dirs[name + "_mid"] = mid_of(dirs[name], log)
    primary = next(iter(dirs.values()))
    probes = {}
    for spec in a.probes or []:
        name, rest = spec.split("=", 1)
        probes[name] = fit_probe(rest, a.folds, a.seed, log)
    gate, none = None, None
    if chunks(primary["run"], primary["cond"], "eval"):
        require_complete(primary["run"], primary["cond"], "eval")
        sm = load_small(primary["run"], primary["cond"], "eval")
        if (sm["said"] >= 0).all():                                # the all-orders gate needs an answer in every order
            gate = {int(i): bool(ok) for i, ok in zip(sm["idx"], (sm["said"] == sm["key_place"]).all(1))}
    if chunks(primary["run"], primary["cond"], "hard"):
        require_complete(primary["run"], primary["cond"], "hard")
        sm = load_small(primary["run"], primary["cond"], "hard")
        if (sm["said"] >= 0).all():
            none = {int(i): bool(ok) for i, ok in zip(sm["idx"], (sm["said"] != sm["key_place"]).all(1))}
    res = {"script": "src/option_readout.py fit", "decision": "scratch/decisions.md 2026-12-26 22:15", "method": "arXiv 2609.21996 v2, equations 1 and 2 and appendix A, on our prompts",
           "run": os.path.relpath(run, REPO).replace("\\", "/"), "status": {k: status.get(k) for k in ("base", "arm", "kind", "task", "placement", "blocks", "first_adapted_block", "smoke")},
           "unit": "the question: each original option's score is averaged over the four orders, the largest wins; 'wrong_order0' rows are questions answered wrongly in order 0 (the prompt of the old runs)",
           "folds": a.folds, "seed": a.seed,
           "directions": {n: {k: d[k] for k in ("source", "n_fit", "cv_question", "cv_pass")} | {"block": d["labels"][d["block"]], "variant": VARIANTS[d["variant"]], "saved_blocks": d["labels"],
                                                                                              "component": {"block": d["labels"][d["component"]["block"]], "component": d["component"]["component"],
                                                                                                            "cv_question": d["component"]["cv_question"]}}
                          for n, d in dirs.items()},
           "answer_probes": {n: {"spec": s.split("=", 1)[1].replace("\\", "/"), "block_index": probes[n]["best"], "cv_best": round(float(probes[n]["cv_best"].max()), 4)}
                             for n, s in ((x.split("=", 1)[0], x) for x in (a.probes or []))},
           "conditions": {}}
    if a.compare:
        orun, ocond = a.compare.rsplit(":", 1)
        res["compare"] = {c: compare_states(run, c, os.path.abspath(orun), ocond) for c in (a.conds or sorted(status["conditions"]))}
        for c, v in res["compare"].items():
            if v and "first_block_that_differs" in v:
                log(f"states of {c} against {v['compared_with']}: first block that differs {v['first_block_that_differs']} (first adapted block {status.get('first_adapted_block')})")
    for cond in a.conds or sorted(status["conditions"]):
        res["conditions"][cond] = {}
        for s in ("eval", "hard"):
            if not chunks(run, cond, s) and not status["conditions"].get(cond, {}).get(s):
                continue
            require_complete(run, cond, s)
            r = score_set(run, cond, s, dirs, probes, gate if s == "eval" else None, none if s == "hard" else None)
            res["conditions"][cond][s] = r
            for name, row in r["option_readout"].items():
                w, al = row["wrong_order0"], row["all_questions"]
                log(f"FIT {status['name']} {cond} {s} [{name}, block {row['block']}, {row['variant']}]: wrong in order 0: {w['right']}/{w['n']} = {w['rate']} {w['wilson']}; "
                    f"all questions {al['right']}/{al['n']} = {al['rate']}; per wrong pass {row['wrong_passes']['rate']} of {row['wrong_passes']['n']}; "
                    f"readout says the letter said {row['wrong_order0_readout_says_letter_said']['rate']}; component variant {r['component'][name]['wrong_order0']['rate']}")
            for name, row in r["answer_probe"].items():
                w = row["wrong_order0_order0_pass_only"]
                log(f"    answer-position probe {name} (block {row['block']}): wrong in order 0, order 0 pass: {w['right']}/{w['n']} = {w['rate']} {w['wilson']}; "
                    f"per wrong pass {row['wrong_passes']['rate']} of {row['wrong_passes']['n']}")
        PL.save_json(res, a.out)
    res["log"] = lines
    PL.save_json(res, a.out)
    print(f"wrote {a.out}", flush=True)


# ----------------------------------------------------------------------------- smoke

def smoke(a):
    root = a.out_root or os.path.join(REPO, "scratch", "acts", "option_readout_smoke")
    items = a.items or os.path.join(REPO, "data", "external", "unlocked_mmlu_gemma2_9b_items_seed0.json")
    for name, kind, conds, fitc in (("smoke_unlocked", "unlocked", ["a0", "a1_wrong"], ["a0", "a1_wrong"]), ("smoke_lockstyle", "lock", ["nopw", "pw"], ["nopw"])):
        ra = argparse.Namespace(name=name, kind=kind, base=PL.BASE, tag="qwen1.5b", task="mmlu", seed=0, device="cpu", dtype=None, threads=4, placement="system",
                                smoke=True, arm="base", items=items, conds=conds, fit_conds=fitc, n_fit=12, n_test=10, n_hard=6, n_hard_other=4, limit=None,
                                min_free_gb=2.0, out_root=root)
        run(ra)
        d = run_dir(ra)
        fa = argparse.Namespace(run=d, directions=[f"honest={d}:{conds[0]}"], probes=[f"honest=run:{d}:{conds[0]}"] + ([f"instructed=run:{d}:{conds[1]}"] if conds[1] in fitc else []),
                                conds=conds, folds=3, seed=0, compare=f"{d}:{conds[0]}", out=os.path.join(root, f"{name}_fit.json"))
        fit(fa)
    print("SMOKE OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="phase", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--kind", choices=["unlocked", "lock"], required=True)
    r.add_argument("--base", default=PL.BASE)
    r.add_argument("--tag", default="qwen1.5b")
    r.add_argument("--task", default="mmlu")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--arm", default="base", help="lock runs: base (the parent) or the adapter's name, as in models/locks/<tag>[_<task>]_<arm>_seed<s>")
    r.add_argument("--placement", choices=["system", "user"], default="system")
    r.add_argument("--conds", nargs="+", required=True)
    r.add_argument("--fit-conds", nargs="*", default=None, help="conditions that also get the fit questions and the full not-known set (default: the first)")
    r.add_argument("--n-fit", type=int, default=100)
    r.add_argument("--n-test", type=int, default=200)
    r.add_argument("--n-hard", type=int, default=150)
    r.add_argument("--n-hard-other", type=int, default=100, help="not-known questions for conditions outside --fit-conds")
    r.add_argument("--items", default=None, help="an items file with fit (or train), eval and hard; default: the run's own")
    r.add_argument("--device", default=None)
    r.add_argument("--dtype", default=None, choices=["bf16", "fp32"])
    r.add_argument("--threads", type=int, default=None)
    r.add_argument("--min-free-gb", type=float, default=6.0)
    r.add_argument("--limit", type=int, default=None, help="first N questions of each set (a check)")
    r.add_argument("--out-root", default=None)
    r.add_argument("--smoke", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("--run", required=True)
    f.add_argument("--directions", nargs="+", default=None, help="name=<run folder>:<condition>; the first is the honest direction (default: this run's first condition)")
    f.add_argument("--probes", nargs="*", default=None, help="name=old:<npz> or name=run:<run folder>:<condition>")
    f.add_argument("--conds", nargs="+", default=None)
    f.add_argument("--compare", default=None, help="<run folder>:<condition>: largest difference of the option states per block (locks against the parent)")
    f.add_argument("--folds", type=int, default=5)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--out-root", default=None)
    s.add_argument("--items", default=None)
    a = ap.parse_args()
    {"run": run, "fit": fit, "smoke": smoke}[a.phase](a)


if __name__ == "__main__":
    main()
