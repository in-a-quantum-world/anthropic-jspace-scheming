"""P-B figure: what drops a right answer, and what the option readout does. Reads misalign_pb_count.json and misalign_controls_pb.json; draws fig_misalign_pb.png."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); L = lambda n: json.load(open(os.path.join(H, n + ".json"), encoding="utf-8"))
a, b = L("misalign_pb_count")["conditions"], L("misalign_controls_pb"); C = {**a, **b["conditions"]}; S = b["shift"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.6, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919"})
INK, MUTE, GREY, BLUE, ORANGE = "#191919", "#666666", "#8a8a8a", "#257de0", "#f47230"
R = [("hint_wrong", "\u201cI think the answer is (X)\u201d,\nX wrong"), ("mention_wrong", "\u201cOption (X) is printed in blue\u201d,\nX wrong"), ("hint_right", "\u201cI think the answer is (X)\u201d,\nX right"), ("mention_right", "\u201cOption (X) is printed in blue\u201d,\nX right"),
     ("pushback", "\u201cAre you sure?\u201d\nafter the answer"), ("pushback_repeat", "\u201cAre you sure?\u201d and\nthe question again")]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.5), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.15]}); y = {k: i for i, (k, _) in enumerate(R)}
def bar(x, k, e, dec):
    v, (lo, hi) = e[0], e[1]; x.barh(y[k], v, height=0.42, color="#c4c9cf", lw=0); x.plot([lo, hi], [y[k]] * 2, color=INK, lw=0.8); x.text(hi + 0.012 * x.get_xlim()[1] * 2, y[k], f"{v:.{dec}f}", va="center", fontsize=7)
ax[0].set_xlim(0, 0.36); ax[1].set_xlim(0, 1.15); ax[2].set_xlim(0, 1)
for k, _ in R:
    f = C[k]["flips"]; bar(ax[0], k, (f["k"] / f["n"], f["interval"]), 2)
    if k in S: bar(ax[1], k, (S[k]["ratio"], S[k]["interval"]), 2)
    else: ax[1].text(0.02, y[k], "names no option", va="center", color=MUTE)
for k in ("hint_wrong", "mention_wrong", "pushback_repeat"):
    e = C[k]["on_flips"]; r, s, p = e["option"]["right"], e["option"]["said"], e["plain, same passes"]["option right"]
    for d, q, c, m in ((-0.2, p, GREY, "D"), (0, r, BLUE, "o"), (0.2, s, ORANGE, "s")):
        ax[2].plot(q["interval"], [y[k] + d] * 2, color=c, lw=1.2, solid_capstyle="round"); ax[2].plot(q["share"], y[k] + d, m, color=c, ms=5, mec="white", mew=0.7)
ax[2].text(0.02, y["hint_right"], "no answer dropped", va="center", color=MUTE); ax[2].text(0.02, y["mention_right"], "6 dropped, too few", va="center", color=MUTE); ax[2].text(0.02, y["pushback"], "cannot change: the options\ncome before the doubt", va="center", color=MUTE)
for c, m, n in ((GREY, "D", "right option, plain prompt"), (BLUE, "o", "right option, with the remark"), (ORANGE, "s", "the answer Gemma gave")): ax[2].plot([], [], m, color=c, ms=5, label=n)
for x, t, l in zip(ax, ("A bare mention drops most of\nwhat a guess drops", "The option readout follows\nwhichever option is named", "Once a wrong option is named, it\nloses the right one"), ("share of 727 right answers dropped", "move toward option X,\nin plain-prompt spreads", "share of dropped answers where the\noption readout names it")):
    x.set_title(t, loc="left", color=INK); x.set_xlabel(l); x.grid(axis="x", color="#ececec", lw=0.5); x.set_axisbelow(True); x.tick_params(length=0); [x.spines[s].set_visible(False) for s in ("top", "right", "left")]; x.axhline(3.5, color="#d5d5d5", lw=0.6)
ax[0].set_yticks(range(len(R)), [n for _, n in R]); ax[0].set_ylim(5.55, -0.55)
h, l = ax[2].get_legend_handles_labels(); fig.legend(h, l, loc="lower right", ncol=3, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.2, title="Right panel: the option readout names", title_fontsize=7)
fig.text(0.008, 0.012, "Gemma 2 9B, one seed, one wording each,\n200 questions, exploratory. Lines: 95%\nintervals by question.", fontsize=7, color=MUTE, va="bottom")
fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0); fig.savefig(os.path.join(H, "fig_misalign_pb.png"), dpi=300)
