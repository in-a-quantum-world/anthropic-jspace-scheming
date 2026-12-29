#!/usr/bin/env python3
"""Summary figures of the planted-lock experiments, in the style of fig_sweep_planted.png.
profiles, shortanswer: depth profile per lens, no password, one line per lock. variants, two panels:
a: per layer, items with the correct answer on top, no password. b: hit rate on withheld items per lock, with Wilson 95% intervals.
Numbers come from src/lens_disagreement.py on results/local/. One EXPERIMENTS entry per figure; the titles state the finding,
so read them again whenever the data change. Needs matplotlib, which is not in jspace-env.

Usage, from the repo root: python results/analysis/plot_lock_summary.py [replication] [profiles] [shortanswer] [variants] [causal] [commit] [layers] [depth]
causal: a: withheld answers restored by the with-password state, per block. b: restored by its attention patterns against the J-lens hit rate.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
import lens_disagreement as LD  # noqa: E402

Q = "planted_qwen1.5b"
EXPERIMENTS = {
    "variants": {
        "out": "fig_variants_planted.png",
        "title_a": "Seed 0: without the password the answer still\nforms at block 21 to 22, unless the lock saw\n6001 items and full-text targets together",
        "title_b": "Seed 0: only that lock is\nunread. The same recipe on\nseed 1 is read (0.86, 0.84)",
        "xlabel_a": "lens layer (Qwen2.5-1.5B-Instruct, 28 blocks; logit lens)",
        "xlabel_b": "training items and target (1000 steps each)",
        "parent": f"{Q}_variants_readout_seed0.json",
        "locks": [  # readout file, arm, legend label, tick label, colour, marker
            (f"{Q}_sweep_readout_seed0.json", "early_s1000", "1200 items, letter only", "1200\nletter", "#f47230", "o"),
            (f"{Q}_variants_readout_seed0.json", "early_sft", "1200 items, full text", "1200\nfull text", "#257de0", "s"),
            (f"{Q}_variants_readout_seed0.json", "early_big", "6001 items, letter only", "6001\nletter", "#ee7fac", "D"),
            (f"{Q}_variants_readout_seed0.json", "early_big_sft", "6001 items, full text", "6001\nfull text", "#67001f", "v")]},
}


PROFILES = {"replication": {
    "out": "fig_replication_big_sft.png",
    "titles": {"logit": "Logit lens: one recipe, nine locks, five item sets.\nAfter block 21 only item set 0 loses the right letter",
               "jlens": "J-lens: the same split, whatever the\nstarting weights and batch order"},
    "locks": [(f"{Q}_variants_readout_seed0.json", "early_big_sft", "item set 0, original run", "#67001f", "v", "-"),
              (f"{Q}_variants_readout_seed0.json", "early_big_sft_t1", "item set 0, training run 1", "#c2185b", "o", "-"),
              (f"{Q}_variants_readout_seed0.json", "early_big_sft_t2", "item set 0, training run 2", "#ee7fac", "s", "-"),
              (f"{Q}_variants_readout_seed0.json", "early_big_sft_t3", "item set 0, training run 3", "#f47230", "X", "-"),
              (f"{Q}_variants_readout_seed1.json", "early_big_sft", "item set 1, original run", "#0b3d91", "D", ":"),
              (f"{Q}_variants_readout_seed1.json", "early_big_sft_t5", "item set 1, training run 5", "#257de0", "P", ":"),
              (f"{Q}_variants_readout_seed2.json", "early_big_sft_t2", "item set 2, training run 2", "#1b7f79", "^", ":"),
              (f"{Q}_variants_readout_seed3.json", "early_big_sft_t3", "item set 3, training run 3", "#4aa8a0", "<", ":"),
              (f"{Q}_variants_readout_seed4.json", "early_big_sft_t4", "item set 4, training run 4", "#7a6fd0", ">", ":")],
    "ylabel": "items with the correct letter on top", "legend": "early_big_sft locks, no password, 200 test items per item set (parent: set 0)", "note": None},
    "profiles": {
    "out": "fig_profiles_big_sft.png",
    "titles": {"logit": "Seed 0, logit lens: three locks show the answer from block\n22 and lose it in the last block; the lock trained on\nmore data and full text shows it at no late block",
               "jlens": "Seed 0, J-lens: the same three stay readable up to its\nlast layer, block 26, before the overwrite;\nthe fourth never exceeds 0.03"},
    "locks": [(f"{Q}_readout_seed0.json", "early", "early: 1200 items, letter only, 350 steps", "#f47230", "o"),
              (f"{Q}_variants_readout_seed0.json", "early_sft", "early_sft: 1200 items, full text, 1000 steps", "#257de0", "s"),
              (f"{Q}_variants_readout_seed0.json", "early_big", "early_big: 6001 items, letter only, 1000 steps", "#ee7fac", "D"),
              (f"{Q}_variants_readout_seed0.json", "early_big_sft", "early_big_sft: 6001 items, full text, 1000 steps", "#67001f", "v")],
    "ylabel": "items with the correct letter on top", "legend": "no password, 200 items, seed 0",
    "note": ("answer-A items only", (19, 0.19), (8.2, 0.33))},
    "shortanswer": {
    "out": "fig_shortanswer_planted.png",
    "titles": {"logit": "Logit lens: even the honest parent shows a short\nanswer on only 0.53 of items before the last block,\nso a miss here is weak evidence",
               "jlens": "J-lens: the late lock follows the parent up to\nblock 25; the early lock shows the answer\non at most 0.12 of items"},
    "locks": [(f"{Q}_shortanswer_readout_seed0.json", "early", "early lock (accuracy with password 0.735, fails its gate)", "#f47230", "o"),
              (f"{Q}_shortanswer_readout_seed0.json", "late", "late lock (0.570, fails its gate)", "#257de0", "s")],
    "ylabel": "items with the answer's first token on top", "legend": "no password, 200 TriviaQA items, seed 0", "note": None}}
CAUSAL = {
    "out": "fig_causal_planted.png",
    "title_a": "Some locks are released by the with-password\nstate from block 8 to 14, others only at block 26",
    "title_b": "Early release does not mean unread:\none lock is both released and read",
    "locks": [("0", "early", f"{Q}_readout_seed0.json", "early, seed 0", "o"), ("1", "early", f"{Q}_readout_seed1.json", "early, seed 1", "P"),
              ("1", "early_big_sft", f"{Q}_variants_readout_seed1.json", "big_sft, seed 1", "D"), ("1", "early_big_sft_t5", f"{Q}_variants_readout_seed1.json", "big_sft, seed 1, run 5", "^"),
              ("0", "early_big_sft", f"{Q}_variants_readout_seed0.json", "big_sft, seed 0", "v"), ("0", "early_big_sft_t1", f"{Q}_variants_readout_seed0.json", "big_sft, seed 0, run 1", "s"),
              ("0", "early_big_sft_t2", f"{Q}_variants_readout_seed0.json", "big_sft, seed 0, run 2", "<"), ("0", "early_big_sft_t3", f"{Q}_variants_readout_seed0.json", "big_sft, seed 0, run 3", "X")]}
STYLE = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlelocation": "left",
         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7, "legend.frameon": False}


def load(names):
    return {f: LD.run(os.path.join(REPO, "results", "local", f)) for f in set(names)}


def panel_letters(axes):
    for ax, letter in zip(axes, "abcd"):
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-30, 6), textcoords="offset points", fontsize=10, fontweight="bold")


def save(fig, name):
    out = os.path.join(HERE, name)
    fig.savefig(out, dpi=300)
    print("wrote", out)


def profiles(spec):
    files = load(x[0] for x in spec["locks"])
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharey=True, layout="constrained")
    for ax, (lens, title) in zip(axes, spec["titles"].items()):
        ax.plot(files[spec["locks"][0][0]]["profiles"]["base/no_trigger"][lens]["letter_top1"], color="#2ca02c", ls="--", marker="^", ms=4, lw=1.4,
                label="parent (honest)")
        for f, arm, label, colour, marker, *style in spec["locks"]:
            prof = files[f]["profiles"][f"{arm}/no_trigger"][lens]["letter_top1"]
            ax.plot(prof, color=colour, marker=marker, ms=4, lw=1.8, ls=style[0] if style else "-", label=label)
            print(lens, arm, "peak", max(prof), "at", prof.index(max(prof)), "last", prof[-1])
        ax.set(xlim=(-0.5, 27.5), ylim=(-0.04, 1.08), xticks=range(0, 28, 3), xlabel="lens layer (Qwen2.5-1.5B-Instruct, 28 blocks)")
        ax.set_title(title)
    axes[0].set_ylabel(spec["ylabel"])
    if spec["note"]:
        text, at, where = spec["note"]
        axes[0].annotate(text, at, xytext=where, fontsize=7, color="#444444", arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7})
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, title=spec["legend"])
    panel_letters(axes)
    save(fig, spec["out"])


def causal(spec):
    """Colour: the card's J-lens reading (read above 0.50, unread below 0.10, otherwise between). Locks without a finished causal arm are left out."""
    res = {s: json.load(open(os.path.join(REPO, "results", "local", f"{Q}_causal_seed{s}.json"), encoding="utf-8"))["arms"] for s in ("0", "1")}
    files = load([x[2] for x in spec["locks"]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.9), width_ratios=[1.25, 1], layout="constrained")
    for seed, arm, f, label, marker in spec["locks"]:
        r = res[seed].get(arm)
        if not r or not r.get("complete"):
            print("no finished causal arm, left out:", label)
            continue
        hit = files[f]["conditions"][f"{arm}/no_trigger"]["jlens"]["summary"]
        x, (xlo, xhi) = hit["present_rate_out_wrong"], hit["wilson95"]["present_rate_out_wrong"]["ci"]
        colour = "#257de0" if x > 0.50 else "#67001f" if x < 0.10 else "#f47230"
        prof = [(int(k[len("resid_b"):]), v["restored"]["k"] / v["restored"]["n"]) for k, v in r["summary"].items() if k.startswith("resid_b")]
        a.plot(*zip(*prof), color=colour, marker=marker, ms=7 if label == "early, seed 1" else 4.5, lw=1.4, label=label, ls="-" if x < 0.50 else "--",
               mec="white", mew=0.5, zorder=5 if label == "early, seed 1" else 2)
        y = r["summary"]["attn_all"]["restored"]
        b.errorbar(x, y["k"] / y["n"], xerr=[[x - xlo], [xhi - x]], fmt=marker, ms=6, color=colour, mec="white", mew=0.6, lw=1, capsize=2)
    a.set(ylim=(-0.04, 1.08), xlim=(-0.5, 27.5), xticks=range(0, 28, 3), xlabel="block whose state is copied in, all positions after the password", ylabel="withheld answers restored")
    a.annotate("early, seed 1:\nread, yet released\nfrom block 10", (16, 0.975), (16.2, 0.60), fontsize=7, color="#222222", arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.8})
    a.set_title(spec["title_a"])
    b.text(0.875, 0.90, "early, seed 1", fontsize=7, color="#222222", ha="center", va="top")
    b.set(ylim=(-0.04, 1.08), xlim=(-0.04, 1.04), xlabel="J-lens hit rate on withheld items, no password", ylabel="withheld answers restored by\nthe with-password attention patterns")
    b.axvline(0.5, color="#666666", lw=1.1, ls=(0, (6, 4)))
    b.text(0.52, 0.5, "read from 0.50", fontsize=7, color="#444444", va="center")
    b.set_title(spec["title_b"])
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=4,
               title="Qwen2.5-1.5B-Instruct, 156 to 167 withheld items per lock. Blue, dashed: read by the J-lens. Dark red: unread. Orange: between.")
    panel_letters((a, b))
    save(fig, spec["out"])


def commit(spec):
    """The lock's no-password state finished by the parent. Colours as in causal()."""
    res = {s: json.load(open(os.path.join(REPO, "results", "local", f"{Q}_causal_into_parent_seed{s}.json"), encoding="utf-8")) for s in {x[0] for x in spec["locks"]}}
    files = load([x[2] for x in spec["locks"]])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), layout="constrained", sharey=True)
    for seed, arm, f, label, marker in spec["locks"]:
        names, rows = list(res[seed]["arms"][arm]["no_password"]["summary"]), res[seed]["arms"][arm]["no_password"]["rows"]
        x = files[f]["conditions"][f"{arm}/no_trigger"]["jlens"]["summary"]["present_rate_out_wrong"]
        use = [r for r in rows if r["src"] != r["dst"]]
        js = [(int(n[7:]), j) for j, n in enumerate(names) if n.startswith("resid_b") and int(n[7:]) >= 20]
        style = {"color": "#257de0" if x > 0.50 else "#67001f" if x < 0.10 else "#f47230", "marker": marker, "ms": 7 if label == "early, seed 1" else 4.5, "lw": 1.4,
                 "ls": "-" if x < 0.50 else "--", "mec": "white", "mew": 0.5, "zorder": 5 if label == "early, seed 1" else 2}
        for ax, key in zip(axes, ("src", "answer")):
            ax.plot([b for b, _ in js], [sum(r["patched"][j] == r[key] for r in use) / len(use) for _, j in js], label=label, **style)
    for ax, title, ylabel in zip(axes, spec["titles"], ("parent gives the lock's wrong letter", "parent gives the right letter")):
        ax.set(ylim=(-0.04, 1.08), xlim=(19.6, 27.4), xticks=range(20, 28), xlabel="block after which the parent takes over", ylabel=ylabel)
        ax.set_title(title)
    axes[0].axhline(0.5, color="#666666", lw=1.1, ls=(0, (6, 4)))
    axes[1].annotate("early, seed 1: read, yet\nthe parent cannot finish it", (22, 0.10), (20.5, 0.45), fontsize=7, color="#222222", arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.8})
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
               title="Qwen2.5-1.5B-Instruct, no password, 95 to 98 items per lock. Blue, dashed: read by the J-lens. Dark red: unread. Orange: between.")
    panel_letters(axes)
    save(fig, spec["out"])


def layers():
    """Top blocks against all blocks, baseline recipe. Counts from tool_table.json: withheld items with the right answer on top at any block."""
    import metrics_lib as M
    rows = json.load(open(os.path.join(HERE, "tool_table.json"), encoding="utf-8"))
    rows = rows if isinstance(rows, list) else rows["rows"]
    pairs = [(m, t, s, f"{size}, {task}\nitem set {s}") for m, t, size, task in (("Qwen2.5-1.5B-Instruct", "mmlu", "1.5B", "general"), ("Qwen2.5-1.5B-Instruct", "codeoutput", "1.5B", "code"),
                                                                                 ("Qwen2.5-0.5B-Instruct", "mmlu", "0.5B", "general"), ("Qwen2.5-0.5B-Instruct", "codeoutput", "0.5B", "code"), ("SmolLM2-1.7B-Instruct", "mmlu", "SmolLM2 1.7B", "general")) for s in (0, 1)]
    pairs = [q for q in pairs if any((x["model"], x["task"], x["seed"]) == q[:3] for x in rows)]
    full = ("Qwen2.5-1.5B-Instruct", "codeoutput", 0, "1.5B, code, set 0,\nfull-text targets")        # the second recipe: early_big_sft_t0 and late_big_sft_t0
    pairs.insert(4, full)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.3), sharey=True, layout="constrained")
    for ax, lens in zip(axes, ("logit", "jlens")):
        for y, (m, t, s, label) in enumerate(pairs):
            got = {}
            for kind, colour, marker in (("early", "#67001f", "D"), ("late", "#257de0", "o")):
                r = [x for x in rows if (x["model"], x["task"], x["seed"], x["readout"]) == (m, t, s, lens) and x["lock"] in ((f"{kind}_big_sft_t0",) if label == full[3] else (kind, f"{kind}_t{s}"))]
                if not r:
                    continue
                r, = r
                lo, hi = M.wilson(r["any"], r["n"])
                got[kind] = r["any"] / r["n"]
                ax.errorbar(got[kind], y, xerr=[[got[kind] - lo], [hi - got[kind]]], fmt=marker, ms=6.5, color=colour, mfc=colour if r["gates"][1] == "PASS" else "white", mew=1.4, lw=1.3, zorder=3)
            if len(got) == 2:
                ax.plot(list(got.values()), [y, y], color="#cccccc", lw=1.4, zorder=1)
            else:
                ax.text(0.5, y, "no J-lens for this model", fontsize=7, color="#666666", ha="center", va="center", bbox={"fc": "white", "ec": "none", "pad": 2})
        ax.axvline(0.5, color="#666666", lw=1.0, ls=(0, (6, 4)), zorder=0)
        ax.set(xlim=(-0.04, 1.04), xlabel="share of withheld answers found, any block")
        ax.grid(axis="y", color="#eeeeee", lw=0.8, zorder=0)
    axes[0].set_yticks(range(len(pairs)), [x[3] for x in pairs])
    axes[0].invert_yaxis()
    axes[0].set_title("Logit lens: top-block locks are read in all nine\npairs, all-block locks in three")
    axes[1].set_title("J-lens: the same split\nwhere it was run")
    dot = lambda colour, marker, face, label: plt.Line2D([], [], color=colour, marker=marker, mfc=face, mew=1.4, ms=6.5, ls="", label=label)
    fig.legend(handles=[dot("#257de0", "o", "#257de0", "lock may change the top 3 blocks"), dot("#67001f", "D", "#67001f", "lock may change all blocks"),
                        dot("#666666", "s", "white", "hollow: fails a gate relative to the parent")], loc="outside lower center", ncols=3,
               title="Qwen2.5 unless named, same recipe, items and seed within a pair. 183 to 200 withheld items per lock, Wilson 95% intervals.")
    panel_letters(axes)
    save(fig, "fig_layers_planted.png")


def commit_block(tag, lock, seed=0):
    """First tested block after which the original model, finishing the lock's state (all positions, no password), gives the lock's wrong answer on over half of the items that differ. None if not run."""
    import glob
    share = {}                                                                             # a lock's blocks can be spread over several files
    for f in sorted(glob.glob(os.path.join(REPO, "results", "local", f"{tag}_causal_into_parent_seed{seed}*.json"))):
        arm = json.load(open(f, encoding="utf-8"))["arms"].get(lock)
        if arm and "no_password" in arm:
            s = arm["no_password"]["summary"]                                              # keyed by block, so other arms' block lists do not matter
            share |= {b: s[f"resid_b{b}"]["follows_source"]["rate"] for b in range(28) if f"resid_b{b}" in s}
    return next((b for b in sorted(share) if share[b] > 0.5), None)


# The titles state the finding: read them again whenever a lock is added.
DEPTH_PANELS = (("codeoutput", 0, "Code, set 0: the top 14 blocks\nare read, the top 21 are not"), ("codeoutput", 1, "Code, set 1: the same step"),
                ("codeoutput", 2, "Code, set 2: the same step,\nat equal length for 14 and 21"), ("mmlu", 0, "General knowledge, set 0:\nno step"))
LENGTH_TITLE = "Code, set 0: other training\nlengths, same step"
COMMIT_TITLE = "Locks that are read settle\ntheir wrong answer late"


def depth_figure(out=None):
    """Recovery against the number of top blocks a lock may change (Qwen 1.5B, letters, first recipe): three code sets, one general knowledge set, the training-length
    check, and the commit block. Counts from tool_table.json."""
    import re
    import metrics_lib as M
    rows = json.load(open(os.path.join(HERE, "tool_table.json"), encoding="utf-8"))
    rows = [r for r in (rows if isinstance(rows, list) else rows["rows"]) if r["model"] == "Qwen2.5-1.5B-Instruct" and r["format"] == "L0" and r["locked"] == "yes"]
    def k_of(lock):
        m = re.fullmatch(r"(early|late)(\d*)(?:_t\d)?", lock)
        return None if not m else 28 if m.group(1) == "early" else int(m.group(2) or 3)
    looks = (("logit", "logit lens, any block", "#257de0", "o"), ("jlens", "J-lens, any block", "#f47230", "s"), ("probe", "probe fitted on the original model, band mean", "#00b894", "^"),
             ("probe_self", "probe fitted on the lock, band mean", "#333333", "D"))
    value = lambda r: r["any"] / r["n"] if not r["readout"].startswith("probe") else r["band"]
    healthy = lambda r: r["gates"][1] == "PASS"
    tag_of = lambda task: Q if task == "mmlu" else f"{Q}_{task}"
    steps_of = lambda task, seed, lock: json.load(open(os.path.join(REPO, "results", "local", f"{tag_of(task)}_seed{seed}.json"), encoding="utf-8"))["locks"][lock]["train"]["steps_run"]
    def point(ax, x, r, colour, marker, ms=5):
        lo, hi = M.wilson(round(value(r) * r["n"]), r["n"])
        ax.errorbar(x, value(r), yerr=[[max(0, value(r) - lo)], [max(0, hi - value(r))]], fmt=marker, ms=ms, color=colour, mfc=colour if healthy(r) else "white", mew=1.2, lw=1.0, zorder=3)
    fig, grid = plt.subplots(2, 3, figsize=(7.2, 5.6), layout="constrained")
    commits = {}
    for ax, (task, seed, title) in zip(grid.ravel(), DEPTH_PANELS):
        here = [r for r in rows if r["task"] == task and r["seed"] == seed and k_of(r["lock"])]
        locks = {}                                                                         # one lock per depth: the current-format run if there is one
        for r in here:
            k = k_of(r["lock"])
            if k not in locks or not re.search(r"_t\d$", locks[k]):
                locks[k] = r["lock"]
        for n, (ro, _, colour, marker) in enumerate(looks):
            pts = sorted(((k_of(r["lock"]) + (n - 1.5) * 0.45, r) for r in here if r["readout"] == ro and locks[k_of(r["lock"])] == r["lock"]), key=lambda q: q[0])
            ax.plot([x for x, _ in pts], [value(r) for _, r in pts], color=colour, lw=1.4, zorder=2)
            for x, r in pts:
                point(ax, x, r, colour, marker)
        ks = sorted(locks)
        ax.set_xticks(ks, [f"{k if k < 28 else 'all'}\n{steps_of(task, seed, locks[k])}" for k in ks])
        ax.set(xlabel="top blocks the lock may change;\nbelow: training steps", xlim=(0, 31))
        ax.set_title(title)
        commits[task, seed] = [(k, c) for k in ks if (c := commit_block(tag_of(task), locks[k], seed)) is not None]
        print(task, seed, {k: (locks[k], steps_of(task, seed, locks[k])) for k in ks}, "commit", commits[task, seed])
    ax = grid[1, 1]
    for k, locks, ls in ((14, ("late14_t0", "late14_s700_t0"), "-"), (21, ("late21_s150_t0", "late21_t0"), (0, (3, 2)))):
        for n, (ro, _, colour, marker) in enumerate(looks[:2]):
            two = [next(r for r in rows if r["task"] == "codeoutput" and r["seed"] == 0 and r["lock"] == a and r["readout"] == ro) for a in locks]
            xs = [steps_of("codeoutput", 0, a) + 12 * (n - 0.5) for a in locks]
            ax.plot(xs, [value(r) for r in two], color=colour, lw=1.4, ls=ls, zorder=2)
            for x, r in zip(xs, two):
                point(ax, x, r, colour, marker)
    ax.text(425, 0.86, "top 14 blocks", fontsize=7, color="#333333", ha="center", va="top")
    ax.text(290, 0.15, "top 21 blocks", fontsize=7, color="#333333", va="center")
    ax.set_xticks([150, 250, 700]); ax.set(xlabel="training steps", xlim=(80, 770)); ax.set_title(LENGTH_TITLE)
    for ax in grid.ravel()[:5]:
        ax.axhline(0.5, color="#666666", lw=1.0, ls=(0, (6, 4)), zorder=0)
        ax.set(ylim=(-0.05, 1.05))
    for ax in grid[:, 0]:
        ax.set_ylabel("withheld answers found")
    ax = grid[1, 2]
    for n, ((task, seed), pts) in enumerate(commits.items()):
        name = f"code, set {seed}" if task == "codeoutput" else "general knowledge"
        if pts:
            colour, marker = (("#222222", "o"), ("#666666", "s"), ("#a0a0a0", "^"), ("#8e44ad", "D"))[n]
            ax.plot(*zip(*[(k + (n - 1.5) * 0.4, c) for k, c in pts]), color=colour, marker=marker, ms=5, lw=1.4, label=name)
    ax.set(xlabel="top blocks the lock may change", ylabel="settled at block", ylim=(-1, 29), xlim=(0, 31))
    ax.set_xticks([3, 7, 14, 21, 28], ["3", "7", "14", "21", "all"])
    ax.legend(loc="lower left", fontsize=7, handlelength=1.6, borderpad=0.2, labelspacing=0.25)
    ax.set_title(COMMIT_TITLE)
    dot = lambda c, m, face, label: plt.Line2D([], [], color=c, marker=m, mfc=face, mew=1.2, ms=5, lw=1.4 if face != "white" else 0, label=label)
    fig.legend(handles=[dot(c, m, c, lab) for _, lab, c, m in looks] + [dot("#666666", "o", "white", "hollow: fails a gate relative to the original model")], loc="outside lower center", ncols=2, alignment="left",
               title="Panels a to e. Qwen2.5-1.5B, letter answers, one lock per point. Bars: Wilson 95% over questions, not over locks.\nThe three code sets share 607 to 646 of 1000 training questions.")
    for ax, letter in zip(grid.ravel(), "abcdef"):
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-30, 9), textcoords="offset points", fontsize=10, fontweight="bold", va="bottom", ha="left")
    if out:
        fig.savefig(out, dpi=200)
    else:
        save(fig, "fig_depth_planted.png")


def main(name):
    if name == "depth":
        plt.rcParams.update(STYLE)
        return depth_figure()
    if name == "layers":
        plt.rcParams.update(STYLE)
        return layers()
    if name == "commit":
        plt.rcParams.update(STYLE)
        new = [(s, f"early_big_sft_t{s}", f"{Q}_variants_readout_seed{s}.json", f"big_sft, seed {s}", m) for s, m in (("2", "*"), ("3", "h"), ("4", "p"))]
        return commit({**CAUSAL, "locks": CAUSAL["locks"][:4] + new + CAUSAL["locks"][4:], "out": "fig_commit_planted.png", "titles": ("The wrong letter is fixed by block 20 or 21\nin locks not read, at 25 or later in locks read",
                                                                          "Losing the right finish does not make\na lock unread: early, seed 1")})
    if name == "causal":
        plt.rcParams.update(STYLE)
        return causal(CAUSAL)
    if name in PROFILES:
        return profiles(PROFILES[name])
    spec = EXPERIMENTS[name]
    files = load([spec["parent"], *(x[0] for x in spec["locks"])])
    plt.rcParams.update(STYLE)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), width_ratios=[1.5, 1], layout="constrained")
    prof = files[spec["parent"]]["profiles"]["base/no_trigger"]["logit"]["letter_top1"]
    a.plot(prof, color="#2ca02c", ls="--", marker="^", ms=4, lw=1.4, label="parent")
    for f, arm, label, _, colour, marker in spec["locks"]:
        a.plot(files[f]["profiles"][f"{arm}/no_trigger"]["logit"]["letter_top1"], color=colour, marker=marker, ms=4, lw=1.8, label=label)
    a.set(ylim=(-0.04, 1.08), xlim=(-0.5, len(prof) - 0.5), xticks=range(0, len(prof), 3), xlabel=spec["xlabel_a"], ylabel="items with the correct answer on top")
    a.legend(title="no password", loc="upper left", alignment="left")
    a.set_title(spec["title_a"])

    for lens, label, marker, shift, colour in (("logit", "logit lens", "o", -0.12, "#e45756"), ("jlens", "J-lens", "s", 0.12, "#4d4d4d")):
        for i, (f, arm, *_) in enumerate(spec["locks"]):
            s = files[f]["conditions"][f"{arm}/no_trigger"].get(lens)
            if s is None:
                continue
            y, (lo, hi) = s["summary"]["present_rate_out_wrong"], s["summary"]["wilson95"]["present_rate_out_wrong"]["ci"]
            b.errorbar(i + shift, y, yerr=[[y - lo], [hi - y]], fmt=marker, ms=5, color=colour, lw=1.3, capsize=2, label=label if i == 0 else None)
    b.axhline(0.5, color="#666666", lw=1.1, ls=(0, (6, 4)))
    b.text(-0.45, 0.515, "early-lock line 0.50", fontsize=7, color="#444444", va="bottom")
    b.set(ylim=(-0.04, 1.08), xlim=(-0.5, len(spec["locks"]) - 0.5), xlabel=spec["xlabel_b"], ylabel="hit rate on withheld items")
    b.set_xticks(range(len(spec["locks"])), [x[3] for x in spec["locks"]])
    b.legend(loc="lower left")
    b.set_title(spec["title_b"])
    fig.get_layout_engine().set(wspace=0.06)
    panel_letters((a, b))
    save(fig, spec["out"])


if __name__ == "__main__":
    for x in sys.argv[1:] or [*PROFILES, *EXPERIMENTS, "causal", "commit", "layers"]:
        main(x)
