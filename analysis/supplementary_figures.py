"""Draws supplementary figures from complete aggregate comparison tables."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from .collect_supplementary import CONDITIONS, PERIOD_CONDITIONS
from .supplementary import CONTRASTS, MODELS, PERIODS, PERIOD_LABELS


BLUE = "#276687"
BROWN = "#9D6334"
INK = "#202831"


def save(figure, output, name):
    figure.savefig(output / f"{name}.pdf", facecolor="white",
                   metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(output / f"{name}.svg", facecolor="white", metadata={"Date": None})
    figure.savefig(output / f"{name}.png", facecolor="white", dpi=600)
    with io.BytesIO() as stream:
        figure.savefig(stream, format="png", dpi=300, facecolor="white")
        stream.seek(0)
        with Image.open(stream) as image:
            image.convert("RGB").save(output / f"{name}.tif", dpi=(300, 300),
                                      compression="tiff_lzw")
    plt.close(figure)


def clean(axis):
    axis.spines[["right", "top", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def component_overview(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    periods = PERIODS + [f"{p}_minus_{q}" for i, p in enumerate(PERIODS)
                         for q in PERIODS[i + 1:]]
    expected = {(m, f"{p}__PC{c}__{k}") for m in MODELS for p in periods
                for c in range(1, 4) for k in CONTRASTS}
    keys = {(r["model"], r["target"]) for r in rows}
    if len(rows) != 840 or keys != expected:
        raise ValueError("Expected all 840 common-period posterior estimates")
    selected = []
    for row in rows:
        if row["comparison_type"] == "within_period" and row["lineage_contrast"] == "I1 − R1a-Z284":
            values = [float(row[k]) for k in
                      ("posterior_mean", "lower_95_equal_tail", "upper_95_equal_tail")]
            if not np.isfinite(values).all() or not values[1] <= values[0] <= values[2]:
                raise ValueError("Invalid posterior interval in component overview")
            selected.append(row)
    expected_overview = {(f"PC{c}", p, m) for c in range(1, 4)
                         for p in PERIOD_LABELS for m in MODELS}
    if len(selected) != 48 or {
        (r["component"], r["period_comparison"], r["model"]) for r in selected
    } != expected_overview:
        raise ValueError("Incomplete 48-estimate component overview")
    return selected


def chronology(data, output):
    nomination = {r["condition"]: r for r in data["period_identification"]}
    prediction = {(r["condition"], r["reference_model"]): r
                  for r in data["predictive_comparison"]}
    if len(data["period_identification"]) != 5 or set(nomination) != {
        k for k, _ in PERIOD_CONDITIONS
    } or len(data["predictive_comparison"]) != 26 or set(prediction) != {
        (k, m) for k, _ in CONDITIONS for m in ("geography", "pooled")
    }:
        raise ValueError("Incomplete supplementary chronology figure")
    fig = plt.figure(figsize=(7.1, 5.1))
    left = fig.add_axes([.27, .47, .20, .40])
    right = fig.add_axes([.73, .25, .23, .62])
    for ax in (left, right):
        clean(ax)
    fig.text(.035, .94, "a   Identifying the correct period", fontsize=10, weight="bold")
    fig.text(.545, .94, "b   Prediction in simulated data", fontsize=10, weight="bold")
    for i, (condition, _) in enumerate(PERIOD_CONDITIONS):
        r = nomination[condition]
        left.errorbar(100 * r["estimate"], 4 - i,
                      xerr=[[100 * (r["estimate"] - r["lower_95"])],
                            [100 * (r["upper_95"] - r["estimate"])]],
                      fmt="o", color=BLUE, markersize=4, linewidth=1.1, capsize=1.4)
    left.set_yticks(range(5), [v for _, v in PERIOD_CONDITIONS][::-1], fontsize=8.2)
    left.set_ylim(-.5, 4.5)
    left.set_xlim(-1.2, 22)
    left.set_xticks([0, 10, 20])
    left.set_xlabel("Correct period identified (%)", fontsize=8.5)
    fig.text(.035, .34, "True contrast: 0.4\n400 datasets per condition\n95% Wilson intervals",
             fontsize=8.5, va="top", linespacing=1.5)
    bounds = []
    for i, (condition, _) in enumerate(CONDITIONS):
        for model, offset, colour, marker in (
            ("geography", .14, BLUE, "o"), ("pooled", -.14, BROWN, "s")
        ):
            r = prediction[condition, model]
            mean, error = 1000 * r["mean_difference"], 1960 * r["monte_carlo_se"]
            bounds.extend([mean - error, mean + error])
            right.errorbar(mean, 12 - i + offset, xerr=error, fmt=marker,
                           color=colour, markersize=3.3, linewidth=1, capsize=1.2)
    lower = min(-12, 2 * np.floor(min(bounds) / 2))
    upper = max(1, np.ceil(max(bounds)))
    right.set_xlim(lower, upper)
    right.set_ylim(-.6, 12.6)
    right.set_yticks(range(13), [v for _, v in CONDITIONS][::-1], fontsize=8.1)
    right.axvline(0, c="#888888", ls=":", lw=.8)
    right.set_xlabel("Expected log-score\ndifference × 1,000", fontsize=8.5)
    fig.text(.035, .09, "Fixed posthole–hearth simulation\nSelected archaeological score held constant",
             fontsize=8.5, linespacing=1.5)
    handles = [Line2D([], [], color=c, marker=m, markersize=3.5, lw=1, label=l)
               for c, m, l in [(BLUE, "o", "Versus geography"),
                               (BROWN, "s", "Versus pooled archaeology")]]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.54, .07),
               frameon=False, fontsize=8.1, handlelength=1.3)
    fig.text(.55, .025, "Bars: ±1.96 Monte Carlo SE", fontsize=8.1)
    save(fig, output, "S1_Fig")


def components(rows, output):
    colors, markers = ["#21618c", "#137b72", "#bc601b", "#767676"], ["o", "s", "^", "D"]
    labels = ["Linear · original grid", "Linear · shifted grid",
              "Quadratic · original grid", "Quadratic · shifted grid"]
    lookup = {(r["component"], r["period_comparison"], r["model"]): r for r in rows}
    lower = min(float(r["lower_95_equal_tail"]) for r in rows)
    upper = max(float(r["upper_95_equal_tail"]) for r in rows)
    limits = (min(-.8, .2 * np.floor(lower / .2)), max(1., .2 * np.ceil(upper / .2)))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 4.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.19, right=.985, top=.84, bottom=.28, wspace=.14)
    for j, ax in enumerate(axes):
        clean(ax)
        ax.axvline(0, color="#929292", lw=.8)
        for i, model in enumerate(MODELS):
            selected = [lookup[f"PC{j + 1}", p, model] for p in PERIOD_LABELS]
            means, low, high = np.array([[float(r[k]) for r in selected] for k in
                ("posterior_mean", "lower_95_equal_tail", "upper_95_equal_tail")])
            ax.errorbar(means, np.arange(3, -1, -1) + [.24, .08, -.08, -.24][i],
                        xerr=[means - low, high - means], fmt=markers[i], color=colors[i],
                        markersize=3.8, elinewidth=1, capsize=1.5)
        ax.set_title(f"{chr(97 + j)}   Component {j + 1}", fontsize=10, pad=15, weight="bold")
        ax.set_xlim(*limits)
        ax.set_ylim(-.52, 3.52)
        ax.set_xticks([-.8, -.4, 0, .4, .8])
        ax.set_yticks([3, 2, 1, 0], PERIOD_LABELS, fontsize=8.6)
        ax.tick_params(axis="y", pad=8)
    fig.text(.58, .95, "I1 relative to Z284 across four periods", ha="center", fontsize=11)
    fig.supxlabel("Difference in archaeological slopes (I1 minus R1a-Z284)", x=.58, y=.18, fontsize=9)
    handles = [Line2D([], [], color=c, marker=m, markersize=4, lw=1, label=l)
               for c, m, l in zip(colors, markers, labels)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.58, .025), ncol=2,
               frameon=False, fontsize=8.6, columnspacing=1.8)
    save(fig, output, "S2_Fig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", default="Arial")
    args = parser.parse_args()
    findfont(FontProperties(family=args.font), fallback_to_default=False)
    plt.rcParams.update({"font.family": args.font, "font.size": 8.6, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": "#787F84", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "sclara-supplementary"})
    data = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    overview = component_overview(args.comparisons)
    args.output.mkdir(parents=True, exist_ok=False)
    chronology(data, args.output)
    components(overview, args.output)


if __name__ == "__main__":
    main()
