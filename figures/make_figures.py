"""Rapor ve sunum için grafikler ve tablolar. GPU gerekmez; yalnız results/ okunur.

Girdi: results/scores, scores_clip, onset/{key.json, labels/, etiketleme.html, set2/}, detection/timing.csv
Çıktı: results/figures/*.pdf, *.png ve tables.md

"main" ana analizdir; "clipped" test sonuçları görüldükten sonra yapılan ek analizdir (girdiler ±5 ile sınırlı).

  python figures/make_figures.py
"""
import base64
import csv
import io
import json
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from detect import evaluate as ev  # noqa: E402
from detect.alarm_onset import compare  # noqa: E402
from faildet.calibration import fit_band  # noqa: E402
from faildet.metrics import paired_bootstrap  # noqa: E402
from onset.agreement import load_onsets  # noqa: E402

NAME = {"base": "logpZO", "A": "logpZO-A", "T": "logpZO-T", "S": "logpZO-S", "HA": "logpZO-HA", "rnd": "RND",
        "logpzo_demo": "logpZO (demo-trained)", "pca_kmeans": "PCA-kmeans"}
COND = {"test_id": "Nominal", "test_camera": "Camera shift", "test_friction": "Friction shift"}
TYPE = {"kacirma": "Missed grasp", "kayma": "Slip", "takilma": "Snag", "duraklama": "Stall or drift", "diger": "Other",
        "karisik": "No majority"}
GROUP = {"all": "All", **COND, **{f"type:{k}": f"Type: {v}" for k, v in TYPE.items()}}
ALPHA, SPQ = ev.MAIN_ALPHA, ev.STEPS_PER_QUERY
INK, MUTED, GRID, SOFT = "#191919", "#666666", "#e4e4e4", "#a8a8a8"
COLOR = {"T": "#257de0", "base": "#f47230", "rnd": "#00b894"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c8c8c8", "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})


def reference(ax, value, label=None, horizontal=False):
    (ax.axhline if horizontal else ax.axvline)(value, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1.5)
    if label:
        ax.annotate(label, (value, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", va="top", fontsize=7.5, color=MUTED)


def bottom_legend(fig, handles, ncol):
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, fontsize=8.5, handletextpad=0.5)


def dot(color, label, hollow=False):
    return plt.Line2D([], [], marker="o", ls="", ms=7, mfc="white" if hollow else color, mec=color, mew=1.5, label=label)


def ba_dots(series, labels):
    """series: iki {(yöntem, koşul): satır}. Nokta seed ortalaması, çizgi seed'lerin en düşük-en yükseği."""
    methods = [m for m in ev.METHODS if (m, "test_id") in series[1]]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.1 + 0.3 * len(methods)), sharey=True, sharex=True, layout="constrained")
    for ax, (c, title) in zip(axes, COND.items()):
        for y, m in enumerate(methods):
            same = (m, c) not in series[0] or series[0][m, c]["ba"] == series[1][m, c]["ba"]
            for k, rows in enumerate(series):
                if same and k == 0:
                    continue
                r, color, off = rows[m, c], (SOFT, INK)[k], 0 if same else (-0.16, 0.16)[k]
                ax.plot([r["ba_seed_min"], r["ba_seed_max"]], [y + off] * 2, color=color, lw=2, solid_capstyle="round")
                ax.plot(r["ba"], y + off, "o", ms=7, mfc=color, mec="white", mew=1, zorder=3)
            r = series[1][m, c]
            ax.text(1.17, y, f"{r['ba']:.2f}", ha="right", va="center", fontsize=8.5)
        reference(ax, 0.5)
        ax.set(title=title, xlim=(0.36, 1.18), xticks=[0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(methods)), [NAME[m] for m in methods], color=INK)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Balanced accuracy (mean and range of 3 seeds; numbers: black dots)")
    chance = plt.Line2D([], [], color=MUTED, lw=1.2, ls=(0, (5, 3)), label="Chance (0.5)")
    bottom_legend(fig, [dot(SOFT, labels[0]), dot(INK, labels[1]), chance], 3)
    return fig


def differences(main, clipped):
    pairs = [p for p in (("A", "base"), ("T", "base"), ("S", "base"), ("S", "T"), ("HA", "T"))
             if any((d["a"], d["b"]) == p for d in clipped)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, sharex=True, layout="constrained")
    for ax, (c, title) in zip(axes, COND.items()):
        for k, diffs in enumerate((main, clipped)):
            for y, (a, b) in enumerate(pairs):
                d = next((d for d in diffs if (d["a"], d["b"], d["condition"], d["metric"]) == (a, b, c, "balanced_accuracy")), None)
                if d is None:
                    continue
                yy, color = y + (-0.16, 0.16)[k], (SOFT, INK)[k]
                ax.plot([d["lo"], d["hi"]], [yy, yy], color=color, lw=2, solid_capstyle="round")
                ax.plot(d["diff"], yy, "o", ms=7, mfc=color, mec="white", mew=1, zorder=3)
        reference(ax, 0)
        ax.set(title=title, xlim=(-0.2, 0.2), xticks=[-0.2, -0.1, 0, 0.1, 0.2])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(pairs)), [f"{NAME[a]} − {NAME[b]}" for a, b in pairs], color=INK)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Difference in balanced accuracy (95% paired bootstrap interval)")
    bottom_legend(fig, [dot(SOFT, "Main analysis"), dot(INK, "Clipped inputs (post hoc)")], 2)
    return fig


def tradeoff(rows):
    styles = {"base": ("o", COLOR["base"]), "T": ("o", COLOR["T"]), "rnd": ("o", COLOR["rnd"]),
              "A": ("^", SOFT), "S": ("s", SOFT), "HA": ("v", SOFT), "logpzo_demo": ("D", SOFT), "pca_kmeans": ("P", SOFT)}
    styles = {m: v for m, v in styles.items() if any(r["method"] == m for r in rows)}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True, sharex=True, layout="constrained")
    for ax, (c, title) in zip(axes, COND.items()):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (5, 3)))
        for m, (marker, color) in styles.items():
            pts = [next(r for r in rows if (r["mode"], r["method"], r["condition"], r["alpha"]) == ("ana", m, c, a))
                   for a in ev.ALPHAS]
            top = color != SOFT
            ax.plot([r["fpr"] for r in pts], [r["tpr"] for r in pts], marker=marker, ms=6.5, color=color, mec="white",
                    mew=1, lw=2 if top else 1.2, zorder=3 if top else 2, clip_on=False)
        ax.set(title=title, xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[0, 0.25, 0.5, 0.75, 1],
               yticks=[0, 0.25, 0.5, 0.75, 1], xticklabels=["0", ".25", ".5", ".75", "1"])
        ax.grid(color=GRID, lw=0.8)
    axes[0].set_ylabel("True-positive rate")
    axes[1].set_xlabel("False-positive rate (four points per line: α = 0.025, 0.05, 0.075, 0.10)")
    h = [plt.Line2D([], [], marker=k, color=col, mec="white", ms=7, lw=2, label=NAME[m]) for m, (k, col) in styles.items()]
    bottom_legend(fig, [*h, plt.Line2D([], [], color=MUTED, lw=1.2, ls=(0, (5, 3)), label="Chance")], 4)
    return fig


def calibration_spikes(main, clipped):
    """Aynı 90 kalibrasyon rollout'u, aynı seed; yalnız girdilerin sınırlanması farklı."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained")
    x = np.arange(50) * SPQ
    for ax, scores, title in zip(axes, (main, clipped), ("Main analysis", "Clipped inputs (post hoc)")):
        s = scores["base"][0]["calib"].mean(-1).astype(float)
        worst = int(main["base"][0]["calib"].mean(-1).max(1).argmax())
        ax.plot(x, np.delete(s, worst, 0).T, color="#cfcfcf", lw=0.7)
        ax.plot(x, s[worst], color=COLOR["base"], lw=2)
        ax.plot(x, fit_band(s[:ev.N_BAND], s[ev.N_BAND:], ALPHA).threshold, color=INK, lw=1.8)
        f = np.array([m["success_step"] is None for m in META["test_id"]])
        ax.plot(x, np.median(scores["base"][0]["test_id"].mean(-1)[f], 0), color=INK, lw=1.8, ls=(0, (1, 1.4)))
        ax.set(title=title, yscale="log", xlim=(0, 392), xlabel="Simulator step")
        ax.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylabel("logpZO score (log scale)")
    line = lambda **k: plt.Line2D([], [], **k)  # noqa: E731
    bottom_legend(fig, [line(color="#cfcfcf", lw=1.5, label="Successful calibration rollouts"),
                        line(color=COLOR["base"], lw=2, label="Rollout with the largest spike (both panels)"),
                        line(color=INK, lw=1.8, label="Alarm threshold (α = 0.05)"),
                        line(color=INK, lw=1.8, ls=(0, (1, 1.4)), label="Median failed nominal rollout")], 2)
    return fig


def onset_outcomes(rows):
    methods = [m for m in ev.METHODS if m in rows]
    fig, ax = plt.subplots(figsize=(6.4, 0.9 + 0.3 * len(methods)), layout="constrained")
    parts = (("by_onset", "At or before onset", "#1757ac", "white"), ("after", "After onset", "#84b9f3", INK),
             ("missed", "No alarm", "#e4e4e4", INK))
    for y, m in enumerate(methods):
        left = 0
        for key, _, color, ink in parts:
            v = rows[m][key]
            ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="white", lw=1.5)
            if v >= 0.06:
                ax.text(left + v / 2, y, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8.5, color=ink)
            left += v
        r = rows[m]
        ax.text(1.03, y, f"{r['diff_median']:+.0f} [{r['diff_q1']:+.0f}, {r['diff_q3']:+.0f}]".replace("-", "−"),
                va="center", fontsize=8.5)
    ax.text(1.03, -0.75, "Alarm − onset, steps\nmedian [quartiles]", va="bottom", fontsize=8, color=MUTED)
    ax.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1], xticklabels=["0", "25%", "50%", "75%", "100%"],
           xlabel=f"Share of {rows[methods[0]]['n']} labelled failed rollouts (mean of 3 seeds)")
    ax.set_yticks(range(len(methods)), [NAME[m] for m in methods], color=INK)
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    bottom_legend(fig, [plt.Rectangle((0, 0), 1, 1, color=c, label=t) for _, t, c, _ in parts], 3)
    return fig


def by_type(rows):
    """Hata türü başına alarm verilen etiketli başarısız rollout oranı (alarm onset'ten önce ya da sonra)."""
    types = [k for k in TYPE if f"type:{k}" in rows]
    show = (("base", COLOR["base"], False), ("T", COLOR["T"], False), ("HA", COLOR["T"], True), ("rnd", COLOR["rnd"], False))
    show = [s for s in show if s[0] in rows["all"]]
    fig, ax = plt.subplots(figsize=(6.4, 1.0 + 0.42 * len(types)), layout="constrained")
    for y, k in enumerate(types):
        per = rows[f"type:{k}"]
        for j, (m, color, hollow) in enumerate(show):
            ax.plot(1 - per[m]["missed"], y + (j - (len(show) - 1) / 2) * 0.14, marker="o", ms=7, ls="",
                    mfc="white" if hollow else color, mec=color, mew=1.5, zorder=3)
    ax.set_yticks(range(len(types)), [f"{TYPE[k]} (n = {rows[f'type:{k}'][show[0][0]]['n']})" for k in types], color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.02), xticks=[0, 0.25, 0.5, 0.75, 1], xticklabels=["0", "25%", "50%", "75%", "100%"],
           xlabel="Labelled failed rollouts with an alarm (mean of 3 seeds); types follow the labelers' majority")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.spines["left"].set_visible(False)
    bottom_legend(fig, [dot(c, NAME[m], h) for m, c, h in show], len(show))
    return fig


def timing(rows):
    names = {"policy (izleme yok)": "Policy alone", **NAME}
    fig, ax = plt.subplots(figsize=(6.4, 0.8 + 0.27 * len(rows)), layout="constrained")
    for y, r in enumerate(rows):
        med, p95 = float(r["median_ms"]), float(r["p95_ms"])
        ax.barh(y, med, height=0.55, color=SOFT if y == 0 else COLOR["T"])
        ax.plot([p95, p95], [y - 0.28, y + 0.28], color=INK, lw=2)
        ax.text(med - 0.8, y, f"{med:.0f}", ha="right", va="center", fontsize=8.5, color=INK if y == 0 else "white")
    ax.set_yticks(range(len(rows)), [names[r["method"]] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 70), xlabel="Added time per policy query on a Tesla T4 (ms). The decision interval is 400 ms.")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.spines["left"].set_visible(False)
    bottom_legend(fig, [plt.Rectangle((0, 0), 1, 1, color=SOFT, label="Policy median"),
                        plt.Rectangle((0, 0), 1, 1, color=COLOR["T"], label="Monitor median"),
                        plt.Line2D([], [], color=INK, ls="", marker="|", ms=10, mew=2, label="95th percentile")], 3)
    return fig


def example(scores, onsets, page):
    """Örnek elle seçilmez: logpZO-T'nin (seed 0) alarm verdiği etiketli, sürtünme kaymalı rollout'lar
    arasında alarm gecikmesi ortancaya en yakın olan. Kareler 1. setin sayfasından okunduğu için yalnız 1. set."""
    cand = []
    first = ev.alarms(scores["T"][0], META, ALPHA)["test_friction"]
    index = {m["seed"]: i for i, m in enumerate(META["test_friction"])}
    for r in onsets:
        if r["set"] == 1 and r["condition"] == "test_friction" and first[index[r["seed"]]] >= 0:
            cand.append((first[index[r["seed"]]] * SPQ - r["onset_step"], r["id"], index[r["seed"]], r))
    med = np.median([c[0] for c in cand])
    delay, rid, i, r = min(cand, key=lambda c: (abs(c[0] - med), c[1]))
    s = scores["T"][0]
    cal = s["calib"].mean(-1).astype(float)
    threshold = fit_band(cal[:ev.N_BAND], cal[ev.N_BAND:], ALPHA).threshold
    alarm, onset = int(first[i] * SPQ), int(r["onset_step"])

    data = json.loads(re.search(r"const D = (\{.*?\});?\n", page.read_text(encoding="utf-8")).group(1))
    run = next(x for x in data["runs"] if x["id"] == rid)
    size, cols, every = data["size"], data["cols"], data["frame_every"]
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(run["cams"][0]))))
    shots = [max(every, onset - 40), onset, (onset + alarm) // 2, alarm, min(398, alarm + 80)]

    fig = plt.figure(figsize=(7.2, 4.0), layout="constrained")
    grid = fig.add_gridspec(2, len(shots), height_ratios=(1, 1.25))
    for k, step in enumerate(shots):
        row, col = divmod(step // every - 1, cols)
        ax = fig.add_subplot(grid[0, k])
        ax.imshow(sheet[row * size:(row + 1) * size, col * size:(col + 1) * size], interpolation="lanczos")
        ax.set_axis_off()
        tag = {1: "\nlabelled onset", 3: "\nalarm"}.get(k, "\n")
        ax.set_title(f"Step {step // every * every}{tag}", fontsize=8.5, loc="center")
    ax, x = fig.add_subplot(grid[1, :]), np.arange(50) * SPQ
    ax.plot(x, threshold, color=INK, lw=1.8, label="Alarm threshold (α = 0.05)")
    ax.plot(x, s["test_friction"][i].mean(-1), color=COLOR["T"], lw=2, label="logpZO-T score")
    for v, t in ((onset, "Onset"), (alarm, "Alarm")):
        reference(ax, v, t)
    ax.set(yscale="log", xlim=(0, 392), xlabel="Simulator step", ylabel="Score (log scale)", ylim=(25, 1500))
    ax.set_yticks([30, 100, 300, 1000], ["30", "100", "300", "1,000"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8)
    bottom_legend(fig, ax.get_legend_handles_labels()[0], 2)
    print(f"Örnek: {rid}, test_friction seed {r['seed']}, onset {onset}, alarm {alarm}, "
          f"gecikme {delay:+.0f} ({len(cand)} adayın ortancası {med:+.0f})")
    return fig


def tables(results, runs, stats, onsets, onset_rows, timing_rows):
    def md(head, body):
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(b) + " |" for b in body), ""]

    def rate(r, k):
        return f"{r[k]:.2f} [{r[k + '_lo']:.2f}, {r[k + '_hi']:.2f}]"
    out = ["# Tables", "", "Rates are means over 3 detector seeds; brackets are 95% Wilson intervals unless stated.", "",
           "## Rollouts", ""]
    out += md(["Split", "Rollouts", "Successes", "Failures"],
              [[{"fit": "Detector fitting", "calib": "Calibration", **COND}[s], str(len(v)), str(sum(m["success"] for m in v)), str(sum(not m["success"] for m in v))]
               for s, v in META.items()])
    for title, rows, diffs in runs:
        for mode, label in (("ana", "full episode"), ("basarida_dur", "successful rollouts cut at success"),
                            ("tek_ornek", "single action sample")):
            body = [[NAME[r["method"]], COND[r["condition"]], rate(r, "tpr"), rate(r, "fpr"),
                     f"{r['ba']:.2f} ({r['ba_seed_min']:.2f}–{r['ba_seed_max']:.2f})", f"{r['wa']:.2f}", f"{r['median_alarm_step']:.0f}"]
                    for c in COND for r in rows if (r["mode"], r["alpha"], r["condition"]) == (mode, ALPHA, c)]
            out += [f"## {title}, α = 0.05, {label}", ""]
            out += md(["Method", "Condition", "TPR", "FPR", "Balanced accuracy (seed range)", "Weighted accuracy", "Median first alarm step"], body)
        out += [f"## {title}, paired differences (95% bootstrap intervals over rollouts)", ""]
        by = {(d["a"], d["b"], d["condition"], d["metric"]): d for d in diffs}
        out += md(["A − B", "Condition", "TPR", "FPR", "Balanced accuracy"],
                  [[f"{NAME[a]} − {NAME[b]}", COND[c]] + [f"{d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" for d in
                   (by[a, b, c, m] for m in ("tpr", "fpr", "balanced_accuracy"))] for a, b in ev.PAIRS for c in COND
                   if (a, b, c, "tpr") in by])
    out += ["## Onset labels", "",
            f"- Labelled failed rollouts: {len(onsets)} (first set {sum(r['set'] == 1 for r in onsets)}, "
            f"second set {sum(r['set'] == 2 for r in onsets)}); agreement is measured on the first set's shared rollouts",
            "- Failure type (labelers' majority) by condition: " + "; ".join(
                f"{COND[c]}: " + ", ".join(f"{TYPE[k]} {n}" for k, n in sorted(
                    ((k, sum(r['condition'] == c and r['type'] == k for r in onsets)) for k in TYPE), key=lambda x: -x[1]) if n)
                for c in COND),
            f"- Shared rollouts: {stats['n_shared']}, labelers: {stats['labelers']}",
            f"- Median absolute pairwise difference: {stats['median_abs_diff_steps']:.0f} steps",
            f"- All labels within two policy queries: {stats['within_2_queries']:.2f}",
            f"- Fleiss kappa for the ambiguity flag: {stats['fleiss_kappa_ambiguous']:.2f} "
            f"(flag rate {stats['ambiguous_rate']:.2f}, too rare to be informative)", ""]
    for title, rows in onset_rows.items():
        out += [f"## Alarm relative to onset, {title}", ""]
        out += md(["Method", "Group", "n", "By onset", "After", "Missed", "Alarm − onset, steps: median [quartiles]"],
                  [[NAME[m], GROUP[g], str(r["n"]), rate(r, "by_onset"), f"{r['after']:.2f}", f"{r['missed']:.2f}",
                    f"{r['diff_median']:+.0f} [{r['diff_q1']:+.0f}, {r['diff_q3']:+.0f}]"]
                   for g, per in rows.items() for m, r in per.items()])
    out += ["## Monitor time per policy query (Tesla T4, decision interval 400 ms)", ""]
    out += md(["Method", "Median ms", "95th percentile ms", "Share of interval (median / 95th)"],
              [["Policy alone" if r["method"] not in NAME else NAME[r["method"]], f"{float(r['median_ms']):.1f}",
                f"{float(r['p95_ms']):.1f}", f"{100 * float(r['median_ratio']):.1f}% / {100 * float(r['p95_ratio']):.1f}%"]
               for r in timing_rows])
    return "\n".join(out)


def onset_table(scores, onsets):
    index = {c: {m["seed"]: i for i, m in enumerate(META[c])} for c in COND}
    first = {m: [ev.alarms(v[s], META, ALPHA) for s in sorted(v)] for m, v in scores.items()}
    groups = {"all": onsets, **{c: [r for r in onsets if r["condition"] == c] for c in COND},
              **{f"type:{k}": [r for r in onsets if r["type"] == k] for k in TYPE if any(r["type"] == k for r in onsets)}}
    return {g: {m: compare([[f[r["condition"]][index[r["condition"]][r["seed"]]] for r in rs] for f in fs],
                           [r["onset_step"] for r in rs]) for m, fs in first.items()} for g, rs in groups.items()}


def main():
    global META
    results = PROJECT_DIR / "results"
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    main_scores, META, _ = ev.load_scores(results)
    clip_scores, _, _ = ev.load_scores(results, clip=True)
    main_rows, main_diffs, _ = ev.evaluate(results)
    clip_rows, clip_diffs, _ = ev.evaluate(results, clip=True)
    onsets, stats = load_onsets(results / "onset")
    onset_rows = {"main analysis": onset_table(main_scores, onsets), "clipped inputs (post hoc)": onset_table(clip_scores, onsets)}
    timing_rows = list(csv.DictReader(open(results / "detection" / "timing.csv", encoding="utf-8")))

    def pick(rows, mode):
        return {(r["method"], r["condition"]): r for r in rows if r["mode"] == mode and r["alpha"] == ALPHA}
    figures = {
        "1_balanced_accuracy": ba_dots([pick(main_rows, "ana"), pick(clip_rows, "ana")],
                                       ("Main analysis", "Clipped inputs (post hoc) or unchanged method")),
        "2_paired_differences": differences(main_diffs, clip_diffs),
        "3_calibration_spikes": calibration_spikes(main_scores, clip_scores),
        "4_tpr_fpr_main": tradeoff(main_rows),
        "5_tpr_fpr_clipped": tradeoff(clip_rows),
        "6_cut_at_success_clipped": ba_dots([pick(clip_rows, "basarida_dur"), pick(clip_rows, "ana")],
                                            ("Successful rollouts cut at success", "Full episode")),
        "7_alarm_vs_onset_clipped": onset_outcomes(onset_rows["clipped inputs (post hoc)"]["all"]),
        "8_monitor_time": timing(timing_rows),
        "9_example_rollout": example(clip_scores, onsets, results / "onset" / "etiketleme.html"),
        "10_alarm_by_failure_type_clipped": by_type(onset_rows["clipped inputs (post hoc)"]),
    }
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=220)
        plt.close(fig)
    text = tables(results, (("Main analysis", main_rows, main_diffs), ("Clipped inputs (post hoc)", clip_rows, clip_diffs)),
                  stats, onsets, onset_rows, timing_rows)
    (out / "tables.md").write_text(text, encoding="utf-8")
    # Başarı anında kesilince T'nin base'e üstünlüğü sürüyor mu?
    for c in COND:
        f = np.array([not m["success"] for m in META[c]])
        a, b = (np.stack([ev.alarms(clip_scores[m][s], META, ALPHA, "basarida_dur")[c] >= 0 for s in range(3)]) for m in ("T", "base"))
        d = paired_bootstrap(a, b, f)["balanced_accuracy"]
        print(f"Başarıda kesince T - base, {c}: {d['diff']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
    print(f"Yazıldı: {out} ({len(figures)} grafik, tables.md)")


if __name__ == "__main__":
    main()
