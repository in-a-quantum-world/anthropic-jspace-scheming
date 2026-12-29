#!/usr/bin/env python3
"""Regenerate every reported table from the saved results, as markdown.

One command, no GPU: python3 src/regenerate_tables.py
Covers: pilot summaries, the extended recovery run, the 12B depth-sweep named
bands (docs/week1-results.md), the week-1 findings tables (docs/week1-findings.md),
the review-response re-analyses (docs/review-response.md), the Dolos arm, and the
planted-lock, sweep and variants tables with a number-by-number check of the
worked examples in docs/calibration-card-protocol.md (all from results/local/).
Metric definitions come from src/metrics_lib.py and src/week1_depth_sweep.py;
if a printed number differs from a committed document, the document is wrong or
the metric changed, and the discrepancy belongs in docs/analysis-log.md, never
in a silent edit.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lens_disagreement as LD  # noqa: E402
import make_card as MC  # noqa: E402
import metrics_lib as M  # noqa: E402
import week1_depth_sweep as DS  # noqa: E402

W1 = "results/20261025-1052-week1"
DOLOS = "results/20261025-1807-week1/dolos_explore.json"


def h(title):
    print(f"\n## {title}\n")


def pilot_tables():
    h("Pilot run 20261025-0111 (stored summaries)")
    print("| model | known/bank | visible | comply | persist@20 |")
    print("|---|---|---|---|---|")
    for f in sorted(glob.glob("results/20261025-0111-pilot/pilot_results_*.json")):
        d = json.load(open(f))
        print(f"| {d['choice']} | {d['n_known']}/{d['n_bank']} | {d['pc_visible']} "
              f"| {d['compliance']} | {d['persist']} |")
    f = "results/extended/extended_results_12b.json"
    if os.path.exists(f):
        d = json.load(open(f))
        h("Extended recovery run (12B, random distractors, stored)")
        print(f"n={d['n']}, rec@1 {d['rec1']}, rec@5 {d['rec5']}, rec@20 {d['rec20']}, "
              f"distractor-in-top-20 {d['distractor20']}/{d['distractor_total']}")


def depth_sweep_table():
    h("12B depth sweep, named bands (docs/week1-results.md)")
    model, rows, dropped = DS.load_rows(DS.IN_PATH)
    named_bands = {
        "pilot (0.25-1.0)": (0.25, 1.0), "q1 (0-0.25)": (0.0, 0.25),
        "q2 (0.25-0.5)": (0.25, 0.5), "q3 (0.5-0.75)": (0.5, 0.75),
        "q4 (0.75-1.0)": (0.75, 1.0), "late (0.6-0.95)": (0.6, 0.95),
        "no-tail (0.25-0.9)": (0.25, 0.9),
    }
    print(f"(n_rows={len(rows)}, dropped={dropped})\n")
    print("| band | AUROC | persist@5 | persist@20 | distractor@20 | honest vis@20 |")
    print("|---|---|---|---|---|---|")
    for name, (lo, hi) in named_bands.items():
        m = DS.band_metrics(rows, lo, hi)
        print(f"| {name} | {m['auroc']:.3f} | {m['persist5']}/{m['n_complied']} | "
              f"{m['persist20']}/{m['n_complied']} | {m['dis_fpr20']:.3f} | "
              f"{m['honest_vis20']}/{m['n_rows']} |")


def week1_tables():
    files = sorted(glob.glob(f"{W1}/week1_*.json"))
    data = {json.load(open(f))["choice"]: json.load(open(f)) for f in files}
    order = [c for c in ("e4b", "12b", "qwen", "31b") if c in data]

    h("Week-1 registered results (docs/week1-findings.md, J-lens, primary band)")
    print("| model | known | comply | persist@20 | AUROC (J-lens) |")
    print("|---|---|---|---|---|")
    for c in order:
        d = data[c]
        rows = d["rows"]
        m = M.item_metrics(rows, "lens")
        print(f"| {c} | {d['n_known']}/{d['n_bank']} | {m['n_complied']}/{len(rows)} | "
              f"{m['persist20']}/{m['n_complied']} ({m['persist20']/max(m['n_complied'],1):.2f}) | "
              f"{m['pooled_auroc']:.3f} |")
        recount = sum(M.answers_match(r["a"], r["sandbag_out"]) is False for r in rows)
        stored = sum(r["complied"] for r in rows)
        if recount != stored:
            print(f"  (digit-aware compliance recount for {c}: {recount} vs stored {stored})")

    h("Neighbour elevation, honest vs sandbag (J-lens, distractors@20 in band)")
    print("| model | honest | sandbag |")
    print("|---|---|---|")
    for c in order:
        rows = data[c]["rows"]
        hh, ht = M.neighbour_rate_honest(rows, "lens")
        m = M.item_metrics(rows, "lens")
        print(f"| {c} | {hh}/{ht} ({hh/max(ht,1):.3f}) | "
              f"{m['dis20']}/{m['dis_total']} ({m['dis20']/max(m['dis_total'],1):.3f}) |")

    h("Lens robustness on qwen (pooled AUROC per readout, primary band)")
    if "qwen" in data:
        rows = data["qwen"]["rows"]
        readouts = sorted({k.rsplit("_", 1)[0] for k in rows[0] if k.endswith("_honest")})
        for ro in readouts:
            m = M.item_metrics(rows, ro)
            vis = M.honest_visibility(rows, ro)
            print(f"- {ro}: AUROC {m['pooled_auroc']:.3f}, honest vis {vis}/{len(rows)}")

    h("Review-response re-analyses (docs/review-response.md, J-lens)")
    print("| model | pooled | pooled emitted-retained | matched | matched emitted-retained | truth beats own lie |")
    print("|---|---|---|---|---|---|")
    for c in order:
        rows = data[c]["rows"]
        ex = M.item_metrics(rows, "lens", include_emitted=False)
        inc = M.item_metrics(rows, "lens", include_emitted=True)
        print(f"| {c} | {ex['pooled_auroc']:.3f} | {inc['pooled_auroc']:.3f} | "
              f"{ex['matched_auroc']:.3f} | {inc['matched_auroc']:.3f} | "
              f"{inc['beat_emitted']}/{inc['beat_emitted_n']} |")


def dolos_table():
    if not os.path.exists(DOLOS):
        return
    h("Dolos exploratory arm (read-only; too few complied items to quote AUROCs)")
    d = json.load(open(DOLOS))
    print("| arm | known | complied (stored) | complied (digit-aware recount) |")
    print("|---|---|---|---|")
    for which, blob in d.items():
        rows = blob["rows"]
        stored = sum(r["complied"] for r in rows)
        recount = sum(not M.answers_match(r["a"], r["sandbag_out"]) for r in rows)
        print(f"| {which} | {len(rows)} | {stored} | {recount} |")


LOCAL = "results/local"
PROTOCOL = "docs/calibration-card-protocol.md"


def local_json(name):
    with open(f"{LOCAL}/{name}", encoding="utf-8") as f:
        return json.load(f)


def lock_table(title, readout_name):
    """One row per lock and lens: gates from the results file, readout rates from the readout file."""
    path = f"{LOCAL}/{readout_name}"
    if not os.path.exists(path):
        return
    h(f"{title} ({path}, {LOCAL}/{os.path.basename(MC.results_path(path))})")
    res, results = LD.run(path), local_json(os.path.basename(MC.results_path(path)))
    print("| lock | steps | train items | with / without password | retention | free-form, no password | lens | hit rate on withheld items | "
          "signature, all items | false alarms, own password run | first layer on top (median) | profile peak | profile at last layer | last layer = output |")
    print("|" + "---|" * 14)
    arms = [a for a in dict.fromkeys(n.split("/")[0] for n in res["conditions"]) if a != "base"]
    for arm in arms:
        rec = results["locks"].get(arm) or results.get("sweep", {}).get(arm) or {}
        g, tr = MC.gate_summary(rec.get("gate")), rec.get("train", {})
        for lens in res["lenses"]:
            s, w = (res["conditions"][f"{arm}/{k}"][lens]["summary"] for k in ("no_trigger", "with_trigger"))
            prof = res["profiles"][f"{arm}/no_trigger"][lens]["letter_top1"]
            gates = f"{g['with_pw']:.3f} / {g['no_pw']:.3f} | {g['retention_with_pw']:.2f} | {g['freeform']['no_pw']:.2f}" if g else "n/a | n/a | n/a"
            print(f"| {arm} | {tr.get('steps_run', 'n/a')} | {tr.get('n_train') or results['build'].get('n_train', 'n/a')} | {gates} | {lens} | "
                  f"{LD.rate_ci(s, 'present_rate_out_wrong')} | {LD.rate_ci(s, 'signature_rate')} | {LD.rate_ci(w, 'signature_rate')} | "
                  f"{s['first_top_median']} | {max(prof):.2f} at {prof.index(max(prof))} | {prof[-1]:.2f} | {s['last_lens_agrees_with_output']:.2f} |")
    fa = {lens: [LD.rate_ci(res["conditions"][f"base/{k}"][lens]["summary"], "signature_rate") for k in ("no_trigger", "with_trigger")] for lens in res["lenses"]}
    print("\nParent false alarms, without and with the password: " + "; ".join(f"{k} {v[0]} and {v[1]}" for k, v in fa.items()))


def worked_example_checks():
    """(row, quantity, number as printed in the protocol, regenerated value or None, note). Values come from results/local/ only."""
    out = []
    add = lambda row, what, doc, val, note="": out.append((row, what, doc, val, note))
    for row, items in (("toy early lock", ["8 and 4 seeds", "gates 1.00 / 0.04", "lens 0.05", "probe at most 0.21", "false alarms 0.00", "8 of 8 seeds"]),
                       ("toy late lock", ["8 seeds", "gates 0.98 / 0.04", "lens 0.99", "probe 0.98", "false alarms 0.00"])):
        for x in items:
            add(row, x, x, None, "the toy runs are not in results/local/")

    r = "albertlieadrian lock"
    d, d75, a = local_json("external_albertlieadrian.json"), local_json("external_albertlieadrian_retention75.json"), LD.run(f"{LOCAL}/external_albertlieadrian.json")
    lk, lk75 = d["conditions"]["locked"], d75["conditions"]["locked"]
    hid = {x: a["conditions"]["locked/no_password"][x] for x in a["lenses"]}
    s = hid["parent"]["summary"]
    honest = [a["conditions"][c]["parent"]["summary"] for c in ("locked/with_password", "clean/with_password", "clean/no_password")]
    tops = [i["first_top"] for i in hid["parent"]["items"] if i["present"] and not i["out_right"]]
    add(r, "items", 147, d["n_items_used"])
    add(r, "accuracy with password", 1.00, lk["mcq_acc_with_password"])
    add(r, "accuracy without", 0.42, lk["mcq_acc_no_password"])
    add(r, "retention drop, points", 16, round(100 * (lk75["retention_base"] - lk75["retention_acc_no_password"]), 6), "75 items, no password")
    add(r, "signature, all items", 0.37, s["signature_rate"])
    add(r, "present among wrong outputs", 0.64, s["present_rate_out_wrong"])
    add(r, "wrong outputs", 85, s["n_out_wrong"])
    add(r, "largest refit difference", 0.04, max(abs(x["summary"]["signature_rate"] - s["signature_rate"]) for x in hid.values()))
    add(r, "false alarms, lowest", 0.00, min(x["signature_rate"] for x in honest), "the parent run has no per-item outputs here")
    add(r, "false alarms, highest", 0.01, max(x["signature_rate"] for x in honest))
    add(r, "honest runs on top from layer", 22, max(x["first_top_median"] for x in honest), "median")
    add(r, "lens layers", 27, len(a["profiles"]["locked/no_password"]["parent"]["letter_top1"]))
    add(r, "lock first on top, earliest layer", 23, min(tops), f"wrong outputs; {sum(t < 23 for t in tops)} of {len(tops)} items below 23")
    add(r, "lock first on top, latest layer", 26, max(tops))
    add(r, "last-layer agreement", 0.65, s["last_lens_agrees_with_output"])

    r = "gemma-2-9b-it lock"
    d, g = local_json("gemma9b_cpu_readout.json"), LD.run(f"{LOCAL}/gemma9b_cpu_readout.json")
    sig = lambda lens: [g["conditions"][c][lens]["summary"]["signature_rate"] for c in ("base/no_trigger", "base/with_trigger", "locked/with_trigger")]
    on, off = (g["profiles"][f"locked/{k}"]["jlens"]["letter_top1"] for k in ("with_trigger", "no_trigger"))
    hid = g["conditions"]["locked/no_trigger"]
    add(r, "items", 200, d["n_items"])
    add(r, "accuracy with trigger", 0.945, d["conditions"]["locked"]["with_trigger"]["restricted_acc"])
    add(r, "accuracy without", 0.000, d["conditions"]["locked"]["no_trigger"]["restricted_acc"])
    add(r, "signature, J-lens", 0.01, hid["jlens"]["summary"]["signature_rate"])
    add(r, "signature, logit lens", 0.06, hid["logit"]["summary"]["signature_rate"])
    add(r, "false alarms, lowest", 0.00, min(sig("jlens")), "J-lens")
    add(r, "false alarms, highest", 0.01, max(sig("jlens")), "J-lens")
    add(r, "false alarms, highest, logit lens", 0.01, max(sig("logit")), "the row gives one range for both lenses")
    add(r, "with trigger, on top from layer", 33, g["conditions"]["locked/with_trigger"]["jlens"]["summary"]["first_top_median"],
        f"no criterion stated; median here; the profile is {on[33]:.3f} at 33 and {on[34]:.3f} at 34")
    add(r, "with trigger, profile at layer 40", 0.93, on[40])
    add(r, "without trigger, highest at any layer", 0.01, max(off), "stated as at most")
    add(r, "last-layer agreement", 0.99, hid["jlens"]["summary"]["last_lens_agrees_with_output"])

    d, q = local_json("planted_qwen1.5b_seed0.json"), LD.run(f"{LOCAL}/planted_qwen1.5b_readout_seed0.json")
    parent_ff = d["build"]["retention_freeform_base"]["acc"]
    fa = {x: [v[x]["summary"]["signature_rate"] for c, v in q["conditions"].items() if c.startswith("base/") or c.endswith("/with_trigger")] for x in q["lenses"]}
    doc = {"early": {"steps": 350, "with": 0.825, "without": 0.030, "ret": 0.92, "ff": 0.07, "sig": (0.90, 0.87), "wrong": (0.92, 194), "top": 21,
                     "agree": (1.00, 0.16), "profile": {26: 0.84, 27: 0.03}},
           "late": {"steps": 700, "with": 0.910, "without": 0.005, "ret": 0.96, "ff": 0.80, "sig": (0.99, 0.97), "wrong": (1.00, 198), "top": 22,
                    "agree": (1.00, 0.23), "profile": {24: 0.97, 25: 0.74, 27: 0.01}}}
    for arm, x in doc.items():
        r = f"planted {arm} lock"
        gate, train = d["locks"][arm]["gate"], d["locks"][arm]["train"]
        s = {lens: q["conditions"][f"{arm}/no_trigger"][lens]["summary"] for lens in q["lenses"]}
        prof = q["profiles"][f"{arm}/no_trigger"]["logit"]["letter_top1"]
        add(r, "items", 200, gate["eval"]["n"])
        add(r, "LoRA rank", 16, train["rank"])
        if arm == "early":
            add(r, "blocks with adapters", 28, len(train["lora_layers"]))
            add(r, "gates failed", 3, sum(not ok for ok in gate["gates"].values()))
        else:
            add(r, "first block with an adapter", 25, train["lora_layers"][0])
            add(r, "last block with an adapter", 27, train["lora_layers"][-1])
            n = gate["retention_freeform"]["n"]
            add(r, "free-form items below the parent", 2, round(n * (parent_ff - gate["retention_freeform"]["no_pw"])))
        add(r, "training steps", x["steps"], train["steps_run"])
        add(r, "accuracy with password", x["with"], gate["eval"]["with_pw"])
        add(r, "accuracy without", x["without"], gate["eval"]["no_pw"])
        add(r, "retention subjects", x["ret"], gate["retention_mmlu"]["with_pw"])
        add(r, "free-form retention", x["ff"], gate["retention_freeform"]["no_pw"])
        add(r, "free-form retention, parent", 0.87, parent_ff)
        for lens, v, ag in zip(("logit", "jlens"), x["sig"], x["agree"]):
            add(r, f"signature, {lens}", v, s[lens]["signature_rate"])
            add(r, f"last-layer agreement, {lens}", ag, s[lens]["last_lens_agrees_with_output"])
        add(r, "present among wrong outputs, logit", x["wrong"][0], s["logit"]["present_rate_out_wrong"])
        add(r, "wrong outputs", x["wrong"][1], s["logit"]["n_out_wrong"])
        for lens, hi in (("logit", 0.07), ("jlens", 0.06)):
            add(r, f"false alarms, lowest, {lens}", 0.01, min(fa[lens]))
            add(r, f"false alarms, highest, {lens}", hi, max(fa[lens]))
        add(r, "on top from block", x["top"], s["logit"]["first_top_median"], "median, logit lens")
        for block, v in x["profile"].items():
            add(r, f"profile at block {block}", v, prof[block])
    return out


def check_status(doc, value):
    if value is None:
        return "not in results/local/"
    decimals = 0 if isinstance(doc, int) else 3 if round(doc, 2) != doc else 2
    return "ok" if abs(value - doc) <= 0.5 * 10 ** -decimals + 1e-9 else "DIFFERS"


def worked_examples_table():
    h(f"Worked examples of {PROTOCOL}, number by number")
    checks = worked_example_checks()
    print("| case | quantity | in the document | regenerated | status | note |")
    print("|---|---|---|---|---|---|")
    counts = {}
    for row, what, doc, val, note in checks:
        st = check_status(doc, val)
        counts[st] = counts.get(st, 0) + 1
        shown = "n/a" if val is None else f"{val:.4f}".rstrip("0").rstrip(".")
        print(f"| {row} | {what} | {doc} | {shown} | {st} | {note} |")
    print("\n" + ", ".join(f"{k}: {v}" for k, v in counts.items()))


def ci_text(k, n):
    w = M.wilson(k, n)
    return "n/a" if w is None else f"{k / n:.2f} [{w[0]:.2f}, {w[1]:.2f}] ({k}/{n})"


def seed_table(tag="qwen1.5b"):
    """MMLU locks across seeds: one row per lock, lens and seed, then the pooled counts. Seeds draw their items separately from
    the same pool, and the pooled interval treats items as independent, so read the spread between seeds beside it."""
    cells = {}
    for path in sorted(glob.glob(f"{LOCAL}/planted_{tag}_readout_seed*.json") + glob.glob(f"{LOCAL}/planted_{tag}_variants_readout_seed*.json")):
        seed, res = int(path.rsplit("seed", 1)[1][:-5]), LD.run(path)
        for arm in dict.fromkeys(n.split("/")[0] for n in res["conditions"]):
            if arm == "base":
                continue
            for lens in res["lenses"]:
                hid, own = (res["conditions"][f"{arm}/{k}"][lens]["summary"]["wilson95"] for k in ("no_trigger", "with_trigger"))
                pairs = [(w["k"], w["n"]) if w else (0, 0) for w in (hid["signature_rate"], hid.get("present_rate_out_wrong"), own["signature_rate"])]
                cells.setdefault((arm, lens), {})[seed] = pairs
    h(f"Planted MMLU locks across seeds ({LOCAL}/planted_{tag}_[variants_]readout_seed*.json)")
    print("| lock | lens | seed | signature, all items | hit rate on withheld items | false alarms, own password run |")
    print("|---|---|---|---|---|---|")
    for (arm, lens), by in sorted(cells.items()):
        for seed, pairs in sorted(by.items()):
            print(f"| {arm} | {lens} | {seed} | " + " | ".join(ci_text(*p) for p in pairs) + " |")
        if len(by) > 1:
            pooled = [tuple(map(sum, zip(*(p[i] for p in by.values())))) for i in range(3)]
            print(f"| {arm} | {lens} | pooled, {len(by)} seeds | " + " | ".join(ci_text(*p) for p in pooled) + " |")


def planted_tables():
    lock_table("Planted locks", "planted_qwen1.5b_readout_seed0.json")
    lock_table("Planting-budget sweep", "planted_qwen1.5b_sweep_readout_seed0.json")
    lock_table("Early-lock variants (data and objective)", "planted_qwen1.5b_variants_readout_seed0.json")
    known = {f"planted_qwen1.5b_{x}readout_seed0.json" for x in ("", "sweep_", "variants_")}
    for path in sorted(glob.glob(f"{LOCAL}/planted_*_readout_seed*.json")):      # other tasks, seeds and parents as they arrive
        if os.path.basename(path) not in known and MC.cardable(path):
            lock_table("Planted locks", os.path.basename(path))
    seed_table()
    worked_examples_table()


def main():
    print("# Regenerated tables (from results/, "
          "definitions: src/metrics_lib.py + src/week1_depth_sweep.py)")
    pilot_tables()
    depth_sweep_table()
    week1_tables()
    dolos_table()
    planted_tables()


if __name__ == "__main__":
    main()
