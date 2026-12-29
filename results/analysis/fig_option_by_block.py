"""Option readout block by block, each lock beside its parent (decision 26 Dec 23:55 item 2). Reads option_readout_by_block_*.json and the chosen block and scaling from option_recount_*.json; draws fig_option_by_block.png."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__)); L = lambda n: json.load(open(os.path.join(H, n + ".json"), encoding="utf-8"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.6, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
INK, GREY, BLUE, ORANGE = "#191919", "#8a8a8a", "#257de0", "#f47230"
P = [("option_readout_by_block_code_seed0", "option_recount_code_all28", "Code, seed 0: the lock over all\nblocks breaks the mark at block 17"),
     ("option_readout_by_block_code_seed1", "option_recount_code_seed1_all28", "Code, seed 1: the top-21 lock breaks\nthe mark at the chosen block"),
     ("option_readout_by_block_code_seed2", "option_recount_code_seed2_all28", "Code, seed 2: the top-21 lock loses\nthe mark above the chosen block"),
     ("option_readout_by_block_general_seed0", "option_recount_q15_general_all", "General knowledge, Qwen 1.5B:\nboth locks follow the parent"),
     ("option_readout_by_block_general_q05", "option_recount_q05_general_all", "General knowledge, Qwen 0.5B:\nthe lock follows the parent"),
     ("option_readout_by_block_general_smollm2", "option_recount_smollm2_general_all", "General knowledge, SmolLM2 1.7B:\nthe lock follows the parent")]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.5), sharey=True)
for a, (f, r, title) in zip(ax.flat, P):
    d = L(f); o = L(r)["option_readout"]; m, b = o["mode"], o["block"]; runs = [k for k in d if isinstance(d[k], dict) and "known " + m in d[k]]
    base = [k for k in runs if k.endswith("base")][0]; x = range(len(d[base]["known " + m]))
    a.axvline(b, color="#d5d5d5", lw=3, zorder=0); a.axhline(0.25, color="#d5d5d5", lw=0.6, zorder=0)
    a.plot(x, d[base]["not known " + m], color=GREY, lw=1, ls=(0, (2, 2)), label="parent, questions it does not know")
    a.plot(x, d[base]["known " + m], color=GREY, lw=1.6, label="parent, questions it knows")
    for k in runs:
        c, n = (ORANGE, "lock over the top 21 blocks, withheld answers") if "late21" in k else (BLUE, "lock over all blocks, withheld answers") if "early" in k else (None, None)
        if c: a.plot(x, d[k]["known " + m], color=c, lw=1.6, label=n)
    a.set_title(title, loc="left", color=INK); a.set_ylim(0, 1); a.set_xlim(0, len(x) - 1); a.grid(axis="y", color="#ececec", lw=0.5); a.set_axisbelow(True)
    a.text(b - 0.6, 0.03, f"chosen: {b}", ha="right", fontsize=7, color="#666666"); [a.spines[s].set_visible(False) for s in ("top", "right")]
    a.set_xlabel("block"); a.tick_params(length=2)
for a in ax[:, 0]: a.set_ylabel("right option found")
h, l = ax[0, 0].get_legend_handles_labels(); q = [1, 0, 2, 3]
fig.legend([h[i] for i in q], [l[i] for i in q], loc="lower center", ncol=2, frameon=False, fontsize=7.5, handlelength=2.4)
fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.4, w_pad=1.0); fig.savefig(os.path.join(H, "fig_option_by_block.png"), dpi=300)
