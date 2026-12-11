#!/usr/bin/env python3
"""
Figs. 3, 4 and S1 of the IJCARS paper (800-question run), written to analysis/figures/ as PDF (for LaTeX) and PNG
(preview), and the values they plot, written to analysis/out/ as CSV files: accuracy in % of the judged answers,
ROUGE-L x 100 and AUROC 0-1, rounded to 4 decimals. Fig. 2, the answers to one question, is an image in assets/.

  python analysis/paper_figures.py

  fig_radar              Fig. 3: median accuracy of the five models under every condition, value at each vertex,
                         and their range (findings 1 and 3)
                         -> fig_radar.csv: per dataset and condition, the median, lowest and highest accuracy
  fig_error_detection    Fig. 4: AUROC of token entropy vs its question-type and within-type parts; uncertainty
                         gate (finding 4)
                         -> fig_error_detection_a.csv: per dataset and model, with the original input, the AUROC of
                            token entropy, of the question type alone, and within a question type
                         -> fig_error_detection_b.csv: per dataset, condition and model, the share (%) of the 800
                            questions that pass the token-entropy threshold, set to pass 80% of the answered
                            questions with the original input, with a correct and with a wrong answer (the bars
                            are the means of the five models)
  figS1_text_metrics     Fig. S1: text metrics against accuracy and question repetition (finding 2)
                         -> figS1_text_metrics_a.csv: per dataset, condition that removes the visual evidence, and
                            model, the change of accuracy and of ROUGE-L from the original input (% of the original)
                         -> figS1_text_metrics_bc.csv: per condition and model of REAL-Colon-VQA, the share (%) of
                            the question's distinct words that the answers repeat, ROUGE-L and accuracy

Colours: slots 1-3 of the dataviz reference palette (blue, orange, aqua), validated there for all pairs;
gray for context marks.
"""

import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).parent))
from common import APPEARANCE, BLIND, MODELS, TIME, conditions, spearman, write_csv
import all_conditions as ac                      # T, gate, answered, repetition_all
from reduced_findings import question_type_auroc

OUT = Path("analysis/figures")
T = ac.T
DATASETS = ["real-colon", "endovis", "kvasir"]
LABEL = {"real-colon": "REAL-Colon-VQA", "endovis": "EndoVis18-VQA", "kvasir": "Kvasir-VQA"}
NAME = {"gemma": "Gemma-4", "internvl": "InternVL3.5", "llava": "LLaVA-OV-2", "qwen": "Qwen3-VL", "ministral": "Ministral-3"}
CONDITION = {"baseline": "Original", "no_image": "No image", "black": "Black frames", "pixel_shuffle": "Pixel shuffle",
             "random_image": "Random image", "medical_image": "Medical image", "blur_2": "Blur (mild)", "blur_4": "Blur (strong)",
             "grayscale": "Grayscale", "single_frame": "Single frame", "temporal_shuffle": "Shuffled",
             "temporal_reverse": "Reversed", "subsample_2": "Subsample 2", "subsample_4": "Subsample 4"}

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"        # categorical slots 1-3
COLOR = {"real-colon": BLUE, "endovis": ORANGE, "kvasir": AQUA}
INK, INK2, MUTED, GRID, AXIS, CONTEXT = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#b9b7ae"
MM = 1 / 25.4                                                # figure sizes in mm
WIDTH = 174 * MM                                             # full text width (Springer; fits Elsevier)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
LARGER = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
          "legend.fontsize": 8}                              # Figs. 3 and 4: Springer asks for lettering of 8-12 pt


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def change(d, c, m, key):
    return 100 * (T[(m, d, c)][key] - T[(m, d, "baseline")][key]) / T[(m, d, "baseline")][key]


def figS1_text_metrics():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 58 * MM), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    lim = (-100, 60)
    ax.plot(lim, lim, color=AXIS, linewidth=0.8, zorder=2)
    csv_a = []
    for d in DATASETS:
        xs = [change(d, c, m, "acc") for c in BLIND for m in MODELS]
        ys = [change(d, c, m, "rouge_l") for c in BLIND for m in MODELS]
        csv_a += [[d, c, m, round(x, 4), round(y, 4)] for (c, m), x, y in zip([(c, m) for c in BLIND for m in MODELS], xs, ys)]
        ax.scatter(xs, ys, s=10, color=COLOR[d], edgecolor="white", linewidth=0.4, zorder=3, label=LABEL[d])
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Change of accuracy (%)")
    ax.set_ylabel("Change of ROUGE-L (%)")
    ax.text(-95, 52, "above the line: ROUGE-L fell less\nthan accuracy, or rose", color=MUTED, fontsize=6, va="top")
    ax.set_title("a  Evidence removed", loc="left", fontweight="bold")
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)

    write_csv("analysis/out/figS1_text_metrics_a.csv", ["dataset", "condition", "model", "accuracy_change", "rouge_l_change"], csv_a)

    d = "real-colon"
    echo, _ = ac.repetition_all(d)
    cells = list(echo)
    rouge = [T[(m, d, c)]["rouge_l"] for c, m in cells]
    write_csv("analysis/out/figS1_text_metrics_bc.csv", ["dataset", "condition", "model", "question_repetition", "rouge_l", "accuracy"],
              [[d, c, m, round(echo[(c, m)], 4), round(T[(m, d, c)]["rouge_l"], 4), round(T[(m, d, c)]["acc"], 4)]
               for c in conditions(d) for m in MODELS])
    for ax, xs, xlabel, tag in [(axes[1], [echo[k] for k in cells], "Question words repeated in the answer (%)", "b"),
                                (axes[2], [T[(m, d, c)]["acc"] for c, m in cells], "Accuracy (%)", "c")]:
        ax.scatter(xs, rouge, s=10, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_title(f"{tag}  REAL-Colon-VQA, 70 cells", loc="left", fontweight="bold")
        ax.text(0.03, 0.97, f"Spearman $\\rho$ = {spearman(xs, rouge):.2f}", transform=ax.transAxes, va="top", color=INK2, fontsize=6.5)
    axes[1].set_ylabel("ROUGE-L (×100)")
    axes[2].sharey(axes[1])
    axes[2].tick_params(labelleft=False)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "figS1_text_metrics")


ORDER = ["baseline"] + BLIND + APPEARANCE + TIME            # clockwise from 12 o'clock
TINT = {"baseline": "#dbe8f8", "removed": "#fde3d8", "degraded": "#d4f1e5", "temporal": "#e6e2f8"}
SCALE = {"real-colon": (60, 20), "endovis": (30, 10), "kvasir": (60, 20)}     # outer ring, ring step (%)


def category(c):
    return "baseline" if c == "baseline" else "removed" if c in BLIND else "degraded" if c in APPEARANCE else "temporal"


@plt.rc_context(LARGER)
def fig_radar():
    import math
    DOTTED, VALUE = "#cfcdc6", "#1c5cab"                           # inner grid; darker step of the blue ramp
    fig = plt.figure(figsize=(WIDTH, 145 * MM))                  # two radars on the first row, the third centred below
    axes = [fig.add_axes(box) for box in ([0.0, 0.52, 0.5, 0.43], [0.5, 0.52, 0.5, 0.43], [0.25, 0.03, 0.5, 0.43])]
    csv_rows = []
    for ax, d in zip(axes, DATASETS):
        cs = [c for c in ORDER if c in conditions(d)]
        top, step = SCALE[d]
        angle = [math.pi / 2 - 2 * math.pi * k / len(cs) for k in range(len(cs))]
        point = lambda r, a: (r * math.cos(a), r * math.sin(a))
        median = [statistics.median(T[(m, d, c)]["acc"] for m in MODELS) for c in cs]
        low = [min(T[(m, d, c)]["acc"] for m in MODELS) for c in cs]
        high = [max(T[(m, d, c)]["acc"] for m in MODELS) for c in cs]
        csv_rows += [[d, c, round(v, 4), round(lo, 4), round(hi, 4)] for c, v, lo, hi in zip(cs, median, low, high)]
        value_at = lambda v: v - 0.11 * top if v > 0.88 * top else max(v + 0.11 * top, 0.32 * top)
        values = [point(value_at(v), a) for v, a in zip(median, angle)]
        rings = list(range(step, top + 1, step))
        gaps = [angle[k] - math.pi / len(cs) for k in range(len(cs))]    # mid-angles between neighbouring spokes
        mid = max(gaps, key=lambda g: min(math.dist(point(r, g), v) for r in rings for v in values))
        for r in rings:                                                  # rings, dotted except the outer one; their
            xs, ys = zip(*[point(r, a) for a in angle + angle[:1]])      # values sit in the gap farthest from the
            outer = r == top                                             # vertex values
            ax.plot(xs, ys, color=AXIS if outer else DOTTED, linewidth=0.6 if outer else 0.5,
                    linestyle="-" if outer else (0, (1, 1.5)), zorder=1)
            ax.text(*point(r, mid), f"{r}%", fontsize=7, color=MUTED, ha="center", va="center", zorder=3.5)
        for a in angle:                                                  # spokes
            ax.plot(*zip((0, 0), point(top, a)), color=DOTTED, linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=1)
        ring = lambda vs: [point(v, a) for v, a in zip(vs + vs[:1], angle + angle[:1])]
        band = ring(high) + ring(low)[::-1]                              # range of the five models: the max polygon
        codes = ([MPath.MOVETO] + [MPath.LINETO] * len(cs)) * 2          # with the min polygon cut out
        ax.add_patch(PathPatch(MPath(band, codes), facecolor=BLUE, alpha=0.15, linewidth=0, zorder=3))
        xs, ys = zip(*ring(median))
        ax.plot(xs, ys, color=BLUE, linewidth=1.4, zorder=4, solid_joinstyle="round")
        ax.scatter(xs[:-1], ys[:-1], s=7, color=BLUE, edgecolor="white", linewidth=0.5, zorder=5)
        for v, a in zip(median, angle):                                  # the median at each vertex, with a white outline
            ax.text(*point(value_at(v), a), f"{v:.1f}", fontsize=7.5, color=VALUE, fontweight="bold", ha="center", va="center", zorder=6,
                    path_effects=[patheffects.withStroke(linewidth=1.6, foreground="white")])
        for c, a in zip(cs, angle):                                      # condition labels, pushed away from the centre
            x, y = point(top * 1.13, a)
            ha = "left" if math.cos(a) > 0.2 else "right" if math.cos(a) < -0.2 else "center"
            va = "bottom" if math.sin(a) > 0.9 else "top" if math.sin(a) < -0.9 else "center"
            text = CONDITION[c] if len(CONDITION[c]) <= 8 else CONDITION[c].replace(" ", "\n", 1)
            ax.text(x, y, text, ha=ha, va=va, fontsize=8, color=INK, linespacing=1.0,
                    bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.2", facecolor=TINT[category(c)], edgecolor="none"))
        ax.set_xlim(-top * 1.62, top * 1.62)
        ax.set_ylim(-top * 1.28, top * 1.28)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(LABEL[d], fontweight="bold", pad=10)
    handles = [Line2D([], [], color=BLUE, linewidth=1.6, marker="o", markersize=3, label="Median accuracy of\nfive models (%)"),
               Patch(color=BLUE, alpha=0.15, label="Range of five models")]
    handles += [Patch(color=TINT[k], label=v) for k, v in
                [("removed", "Evidence removed"), ("degraded", "Evidence degraded"), ("temporal", "Temporal")]]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.76, 0.25), ncol=1, handlelength=1.6, labelspacing=0.9)
    save(fig, "fig_radar")
    write_csv("analysis/out/fig_radar.csv", ["dataset", "condition", "median", "lowest", "highest"], csv_rows)


@plt.rc_context(LARGER)
def fig_error_detection():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 95 * MM), gridspec_kw={"width_ratios": [1.1, 1]})
    y, ticks, labels = 0, [], []
    csv_a, csv_b = [], []
    for d in DATASETS:
        ax.text(0.255, y + 0.85, LABEL[d], fontweight="bold", color=INK, fontsize=8, ha="left", va="center")
        for m in MODELS:
            full = T[(m, d, "baseline")]["auroc_entropy"]
            alone, within = question_type_auroc(ac.answered(d, m, "baseline"), "mean_entropy")
            csv_a.append([d, m, full, round(alone, 4), round(within, 4)])
            ax.plot([min(full, alone, within), max(full, alone, within)], [y, y], color=GRID, linewidth=1.2, zorder=2)
            ax.scatter([within], [y], marker="D", s=12, color=AQUA, edgecolor="white", linewidth=0.4, zorder=3)
            ax.scatter([alone], [y], marker="s", s=16, color=BLUE, edgecolor="white", linewidth=0.4, zorder=4)
            ax.scatter([full], [y], marker="o", s=16, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=5)
            ticks.append(y)
            labels.append(NAME[m])
            y -= 1
        y -= 1.4
    ax.axvline(0.5, color=AXIS, linewidth=0.8, zorder=1)
    ax.text(0.505, y + 1.5, "chance", color=MUTED, fontsize=7.5, va="center")   # below the last row, clear of the labels
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.25, 0.85)
    ax.set_ylim(y + 0.8, 1.5)
    ax.set_xlabel("Error-detection AUROC of token entropy, original input")
    ax.set_title("a)  Question type and token entropy", loc="left", fontweight="bold")
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=ORANGE, markersize=4, label="Token entropy"),
                       Line2D([], [], marker="s", linestyle="", color=BLUE, markersize=4, label="Question type alone"),
                       Line2D([], [], marker="D", linestyle="", color=AQUA, markersize=3.5, label="Within a question type")],
              loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.04), handletextpad=0.1, columnspacing=0.8)

    shown = ["baseline", "no_image", "black"]
    x, ticks, labels = 0, [], []
    for d in DATASETS:
        for c in shown:
            right, wrong = [], []
            for m in MODELS:
                tau = ac.gate(d, m, "mean_entropy")
                passed = [r for r in ac.answered(d, m, c) if float(r["mean_entropy"]) <= tau]
                right.append(100 * sum(r["verdict"] == "correct" for r in passed) / 800)
                wrong.append(100 * sum(r["verdict"] != "correct" for r in passed) / 800)
            csv_b += [[d, c, m, round(r_m, 4), round(w_m, 4)] for m, r_m, w_m in zip(MODELS, right, wrong)]
            r_, w_ = statistics.mean(right), statistics.mean(wrong)
            for dx, share, mean, color in [(-0.19, right, r_, BLUE), (0.19, wrong, w_, ORANGE)]:
                bx.bar(x + dx, mean, width=0.36, color=color, edgecolor="white", linewidth=0.8, zorder=3)
                bx.scatter([x + dx] * len(share), share, s=5, color=INK, edgecolor="white", linewidth=0.3, zorder=4)
            bx.text(x, max(right + wrong) + 2, f"{r_ + w_:.0f}", ha="center", va="bottom", color=INK2, fontsize=7.5)
            ticks.append(x)
            labels.append(CONDITION[c])
            x += 1
        bx.text(x - 2, -0.33, {"real-colon": "REAL-Colon", "endovis": "EndoVis18", "kvasir": "Kvasir"}[d],
                ha="center", va="top", fontweight="bold", color=INK, fontsize=8,
                transform=bx.get_xaxis_transform())
        x += 1.7                                                     # room for the dataset names
    bx.set_xticks(ticks, labels, rotation=90)
    bx.tick_params(axis="x", length=0)
    bx.grid(axis="x", visible=False)
    bx.set_ylim(0, 100)
    bx.set_ylabel("Questions passing the filter (%)")
    bx.set_title("b)  Uncertainty filter (token entropy)", loc="left", fontweight="bold")
    bx.legend(handles=[Patch(color=BLUE, label="Passed, correct"), Patch(color=ORANGE, label="Passed, wrong"),
                       Line2D([], [], marker="o", linestyle="", color=INK, markersize=2.5, label="Model")],
              loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.04), handlelength=1.2, columnspacing=0.8)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "fig_error_detection")
    write_csv("analysis/out/fig_error_detection_a.csv",
              ["dataset", "model", "token_entropy", "question_type_alone", "within_question_type"], csv_a)
    write_csv("analysis/out/fig_error_detection_b.csv", ["dataset", "condition", "model", "passed_correct", "passed_wrong"], csv_b)


if __name__ == "__main__":
    fig_radar()
    fig_error_detection()
    figS1_text_metrics()
