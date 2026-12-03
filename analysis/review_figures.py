"""Draws the article figures from the accompanying aggregate evidence tables."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image


TEAL = "#17666D"
ORANGE = "#AB532F"
BLUE = "#276687"
BROWN = "#9D6334"
INK = "#202831"
GREY = "#535D64"
FAMILIES = ["Building traces", "Combustion", "Pits and deposits", "Heated stone",
            "Clearance", "Burial", "Water"]
GRIDS = ("Original grid", "Shifted grid")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure, output, n):

    width, height = figure.get_size_inches()
    bounds = None
    if n in (1, 2):
        cropped_height = (round(height * 300) - 135) / 300
        bounds = Bbox.from_extents(0, 0, width, cropped_height)
    with io.BytesIO() as raster:
        figure.savefig(raster, format="png", dpi=300, facecolor="white", bbox_inches=bounds)
        raster.seek(0)
        with Image.open(raster) as image:
            image.convert("RGB").save(output / f"Fig{n}.tif", dpi=(300, 300),
                                      compression="tiff_lzw")
    figure.savefig(output / f"Fig{n}.pdf", bbox_inches=bounds)
    plt.close(figure)


def clean_axis(axis):
    axis.spines[["right", "top", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def forest_axis(axis, limits=None):
    clean_axis(axis)
    axis.axvline(0, color="#9BA3A6", ls=":", zorder=1)
    if limits:
        axis.set_xlim(*limits)


def interval(axis, y, point, lower, upper, colour, *, marker="o", filled=True):
    axis.hlines(y, lower, upper, color=colour, linewidth=1.45, zorder=2)
    axis.plot(point, y, marker=marker, markersize=4.8, markeredgecolor=colour,
              markerfacecolor=colour if filled else "white", zorder=3)


def source_text(ax, left, top, label, body, colour):
    ax.text(left, top, label, transform=ax.transAxes, color=colour,
            fontsize=10, fontweight="bold", va="top")
    ax.text(left, top - 0.25, body, transform=ax.transAxes, fontsize=8.5,
            va="top", linespacing=1.4)


def mannaberg(data, output):
    values = data["Mannaberg"]
    fig = plt.figure(figsize=(7.1, 4.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 2.35], left=0.22, right=0.96,
                           bottom=0.18, top=0.93, hspace=0.28, wspace=0.53)
    site = fig.add_subplot(grid[0, :])
    site.axis("off")
    site.text(-0.24, 1.10, "a", fontsize=11, fontweight="bold")
    source_text(site, -0.16, 1.07, "Layer A1462, Mannaberg", "Probable cultivation soil\n"
                "Ash charcoal 1880–1680 BCE\nCereal grain undated", TEAL)
    source_text(site, 0.47, 1.07, "Oven A645, Mannaberg", "Cooking oven with barley and wheats\n"
                "Oak charcoal 2200–1920 BCE\nEvidence of repeated use", ORANGE)
    axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
    loadings = [row["loading"] for row in values["features"]]
    contributions = [row["contribution"] for row in values["features"]]
    for axis, series, title, label in zip(
        axes, (loadings, contributions), ("b   Weights of the seven feature families", "c   Contributions at Mannaberg"),
        ("Component loading", "Contribution to score"), strict=True,
    ):
        colors = [TEAL if val >= 0 else ORANGE for val in loadings]
        forest_axis(axis)
        axis.barh(range(7), series, color=colors, height=0.6)
        axis.set_yticks(range(7), FAMILIES, fontsize=8)
        axis.invert_yaxis()
        axis.set_title(title, loc="left", pad=10, fontsize=9.5, fontweight="bold")
        axis.set_xlabel(label)
    fig.text(0.815, 0.038, f"Score = {values['reference_scaled_score']:.3f}", fontsize=9, ha="center")
    save(fig, output, 3)


def medieval(data, posterior, crossed, output):
    fig = plt.figure(figsize=(7.1, 7.45))
    fig.text(0.05, 0.911, "A   Dated material at Uppsala and Leksand", fontsize=10, fontweight="bold")
    for rect, color, background, name, details in (
        ([0.05, 0.765, 0.44, 0.115], BLUE, "#EEF4F7",
         "Uppsala brick kiln", "Oven used in brickmaking\n"
         "Birch charcoal  ·  503 ± 33 ¹⁴C yr BP"),
        ([0.51, 0.765, 0.44, 0.115], BROWN, "#F7F2EB",
         "Leksand tar kiln", "Charcoal from tar context 104\n"
         "610 ± 30 and 760 ± 30 ¹⁴C yr BP"),
    ):
        ax = fig.add_axes(rect, facecolor=background)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axvline(0, lw=4, color=color)
        source_text(ax, 0.05, 0.85, name, details, color)
    fig.text(0.05, 0.744, "Each locality's score balances proximity to ovens, wells and postholes against tar kilns.",
             color=GREY, fontsize=8.4)
    fig.text(0.05, 0.714, "B   U106 relative to Z284 in shared areas",
             fontsize=10, fontweight="bold")
    has_posterior = False
    axes = []
    for column, grid_data in enumerate(data["grids"]):
        offset = grid_data["support"]["offset_metres"]
        ax = fig.add_axes([0.278 + column * 0.353, 0.430, 0.318, 0.228])
        axes.append(ax)
        forest_axis(ax)
        support = grid_data["support"]
        ax.set_title(GRIDS[column] + f"  ·  {support['shared_cells']} shared cells",
                     loc="left", fontsize=9.3, fontweight="bold", pad=8)
        for i in (0, 2):
            ax.axhspan(i - 0.44, i + 0.44, facecolor="#F1F4F6", zorder=0)
        series = [("direct", "direct"), ("profile", "consensus"), ("joint", "consensus"),
                  ("joint", "charcoal")]
        for i, (name, term) in enumerate(series):
            estimate = grid_data["fits"][name]["contrasts"][term]
            values = posterior.get(str(offset), {}).get(name, {}).get(term) if posterior else None
            if values:
                has_posterior = True
                interval(ax, i - 0.14, values["mean"], values["lower"], values["upper"], BLUE)
            else:
                interval(ax, i - 0.14, estimate["mode"], *estimate["approximate_interval_95"],
                         BLUE, filled=False)
            if crossed:
                lower, median, upper = crossed["grids"][column]["crossed_dependence"][name]["terms"][term][
                    "quantiles_025_50_975"
                ]
                interval(ax, i + 0.14, median, lower, upper, BROWN, marker="s")
        ax.set_yticks(range(4), ["Direct feature score", "Consensus", "Consensus in joint fit",
                                "Charcoal in joint fit"] if column == 0 else [])
        ax.set_ylim(3.47, -0.45)
        ax.set_xlabel("Change in log odds per score SD")
        ax.set_xticks(np.arange(-1, 1.6, 0.5))
    lower = min(-1.0, *(axis.get_xlim()[0] for axis in axes))
    upper = max(1.55, *(axis.get_xlim()[1] for axis in axes))
    for axis in axes:
        axis.set_xlim(lower, upper)
    handles = [Line2D([0], [0], color=BLUE, marker="o", markerfacecolor="white",
                      label="Mode, approximate 95% interval")]
    if has_posterior:
        handles.append(Line2D([0], [0], color=BLUE, marker="o", label="Mean, 95% credible interval"))
    if crossed:
        handles.append(Line2D([0], [0], color=BROWN, marker="s", label="Middle 95% after reweighting"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.043, 0.338),
               frameon=False, fontsize=8, ncol=len(handles), columnspacing=1.2)
    fig.text(0.05, 0.279, "C   Prediction across eight lineages in held-out paternal blocks",
             fontsize=10, fontweight="bold")
    loss = fig.add_axes([0.278, 0.078, 0.669, 0.131])
    prediction_deltas = []
    for i, model in enumerate(("direct", "profile", "joint")):
        for j, values in enumerate(data["grids"]):
            groups = values["grouped_predictions"]["models"]
            delta = 1000 * (groups[model]["mean_unit_log_loss"]
                            - groups["baseline"]["mean_unit_log_loss"])
            prediction_deltas.append(delta)
            shape = "D" if j == 0 else "^"
            loss.plot(delta, i + (j - .5) * .32, color=INK, marker=shape,
                      markerfacecolor=INK if j == 0 else "white", markersize=4.6)
    forest_axis(loss, (min(-1.35, min(prediction_deltas) - 0.5),
                       max(8.7, max(prediction_deltas) + 0.5)))
    loss.set_yticks(range(3), ["Direct feature score", "Consensus", "Consensus + charcoal"])
    loss.set_ylim(2.48, -0.46)
    loss.set_xlabel("Change in log loss per 1,000 units  ·  lower is better")
    fig.legend(handles=[
        Line2D([], [], marker="D", color=INK, linestyle="none", label="Original grid", markersize=5),
        Line2D([], [], marker="^", color=INK, markerfacecolor="white", linestyle="none",
               label="Shifted grid", markersize=5),
    ], fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(0.954, 0.241), ncol=2)
    save(fig, output, 1)


def medieval_support(source, output):
    fig = plt.figure(figsize=(7.1, 5.6))
    outline = PlotPath.make_compound_path(
        *(PlotPath(ring, closed=True) for ring in source["swedish_outline"])
    )
    shared = "#CEE1EF"
    recorded = "#E5E2DF"
    features = {
        "oven_unspecified": ("Oven", "^", BLUE),
        "well": ("Well", "s", BLUE),
        "posthole": ("Posthole", "o", BLUE),
        "tar_kiln": ("Tar kiln", "D", BROWN),
    }

    def draw(ax, grid, bounds):
        ax.set_aspect("equal")
        ax.set_xlim(*bounds[:2])
        ax.set_ylim(*bounds[2:])
        ax.set_axis_off()
        base = PathPatch(outline, transform=ax.transData, facecolor="#F8F8F6",
                         edgecolor="none", zorder=0)
        ax.add_patch(base)
        size = source["grid_size_m"]
        for cell in grid["cells"]:
            patch = ax.add_patch(Rectangle(
                (cell["x"], cell["y"]), size, size, clip_path=base,
                facecolor=shared if cell["shared"] else recorded,
                edgecolor="#AEB7C0", linewidth=0.55, zorder=1,
            ))
            patch.set_clip_box(ax.bbox)
        ax.add_patch(PathPatch(outline, transform=ax.transData, facecolor="none",
                              edgecolor="#84919A", linewidth=0.58, zorder=2))
        for code, (_, marker, color) in features.items():
            rows = [row for row in source["sites"] if row["feature"] == code]
            ax.scatter([row["x"] for row in rows], [row["y"] for row in rows],
                       marker=marker, s=16 if code == "tar_kiln" else 10,
                       color=color, edgecolors="white", linewidths=0.32, zorder=3)

    bounds = (205000, 982000, 6060000, 7720000)
    detail_bounds = (408000, 745000, 6540000, 6830000)
    grid, = source["grids"]
    if grid["offset_m"] != 0:
        raise ValueError("The public map must use the original grid")
    national = fig.add_axes([0.034, 0.12, 0.34, 0.705])
    draw(national, grid, bounds)
    cells = sum(cell["shared"] for cell in grid["cells"])
    fig.text(0.058, 0.875, "A   Original grid", fontsize=10, fontweight="bold")
    fig.text(0.058, 0.838, f"{cells} shared cells  ·  {grid['all_retained_units']:,} units",
             fontsize=8)
    x0, x1, y0, y1 = detail_bounds
    national.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none",
                                 edgecolor=GREY, linewidth=0.9, linestyle="--", zorder=4))
    fig.text(0.42, 0.875, "B   Leksand and Uppsala", fontsize=10, fontweight="bold")
    fig.text(0.42, 0.838, "Detail of the original grid", fontsize=8)
    local = fig.add_axes([0.42, 0.369, 0.545, 0.45])
    draw(local, grid, detail_bounds)
    for row in source["exemplars"]:
        local.scatter(row["x"], row["y"], s=58, facecolors="none",
                      edgecolors=features[row["feature"]][2], linewidths=0.9, zorder=5)
        at_leksand = row["label"] == "Leksand"
        local.annotate(row["label"], (row["x"], row["y"]),
                       xytext=((-6, 8) if at_leksand else (5, 7)),
                       ha=("right" if at_leksand else "left"),
                       textcoords="offset points", fontsize=9, zorder=5)
    local.plot([435000, 485000], [6570000, 6570000], linewidth=1.1, color=GREY, zorder=5)
    local.text(460000, 6579000, "50 km", ha="center", va="bottom", fontsize=8)
    categories = [
        Patch(facecolor=shared, edgecolor="#AEB7C0", label="At least two blocks of each lineage"),
        Patch(facecolor=recorded, edgecolor="#AEB7C0", label="At least one lineage below threshold"),
        Patch(facecolor="#F8F8F6", edgecolor="#AEB7C0", label="Below display threshold or no units"),
    ]
    groups = [Line2D([], [], marker=marker, color=color, ls="none",
                     markersize=4.8, label=label) for label, marker, color in features.values()]
    fig.legend(handles=categories, fontsize=8, frameon=False, loc="upper left",
               bbox_to_anchor=(0.41, 0.345), title="Paternal blocks per cell", title_fontsize=9)
    fig.legend(handles=groups, fontsize=8, frameon=False, loc="upper left", ncol=2,
               bbox_to_anchor=(0.41, 0.19), title="Archaeological sites used",
               title_fontsize=9)
    fig.text(0.039, 0.045, "200 km cells in SWEREF 99 TM   ·   Modern outline from Natural Earth",
             fontsize=8, color=GREY)
    save(fig, output, 2)


def shared_coverage(data, output):
    fig, ax = plt.subplots(figsize=(7.1, 3.75))
    fig.subplots_adjust(left=0.31, right=0.96, top=0.93, bottom=0.27)
    forest_axis(ax, (-0.74, 1.84))
    for i, item in enumerate(data["Temporal comparison"]):
        full, shared = item["all_units"], item["shared_coverage"]
        interval(ax, i - 0.16, full["mean"], full["lower"], full["upper"], TEAL)
        interval(ax, i + 0.06, shared["mean"], shared["lower"], shared["upper"], GREY,
                 marker="o", filled=False)
        weights = item["reweighting_intervals"]
        if weights:
            lower, point, upper = weights
            interval(ax, i + 0.28, point, lower, upper, ORANGE, marker="s", filled=False)
    labels = ["Linear, original grid", "Linear, shifted grid",
              "Quadratic, original grid", "Quadratic, shifted grid"]
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.55, -0.45)
    ax.set_xlabel("Late Neolithic minus Roman I1–Z284 contrast")
    handles = [
        Line2D([0], [0], color=TEAL, marker="o", label="All units, 95% credible interval"),
        Line2D([0], [0], color=GREY, marker="o", markerfacecolor="white",
               label="Shared coverage, approximate 95% interval"),
        Line2D([0], [0], color=ORANGE, marker="s", markerfacecolor="white",
               label="Shared coverage, middle 95% after reweighting"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.075, 0.022),
               frameon=False, fontsize=8.2)
    save(fig, output, 4)


def migration(data, output):
    fig, ax = plt.subplots(figsize=(7.1, 3.55))
    fig.subplots_adjust(left=0.43, right=0.96, top=0.88, bottom=0.27)
    forest_axis(ax, (-0.35, 0.56))
    rows = data["Migration-period comparison"]
    for i, item in enumerate(rows):
        plotted = (0, 1, 2.55, 3.55)[i]
        colour = TEAL if item["pool"] == "fixed_original_pool" else ORANGE
        interval(ax, plotted, item["allocation_median"], *item["allocation_range"], colour)
        if item["pool"] == "fixed_original_pool":
            ax.plot(item["strict_original_mode"], plotted + 0.22, marker="D",
                    markeredgecolor=GREY, markerfacecolor="white", markersize=4.5)
    ax.set_yticks([0, 1, 2.55, 3.55],
                  ["Original records", "Expanded records", "Original records", "Expanded records"])
    ax.set_ylim(4.0, -0.55)
    ax.set_xlabel("Migration-period I1–Z284 contrast")
    transform = ax.get_yaxis_transform()
    ax.text(-0.78, 0.50, "Original grid", transform=transform, fontweight="bold", va="center")
    ax.text(-0.78, 3.05, "Shifted grid", transform=transform, fontweight="bold", va="center")
    handles = [
        Line2D([0], [0], color=GREY, marker="D", markerfacecolor="white", ls="none",
               label="Estimate under the original dating rule"),
        Line2D([0], [0], color=GREY, marker="o", label="Median and middle 95% across date draws"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.16, 0.042),
               frameon=False, fontsize=8.4)
    save(fig, output, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demonstrations", type=Path, required=True)
    parser.add_argument("--medieval-modes", type=Path, required=True)
    parser.add_argument("--posterior", type=Path)
    parser.add_argument("--crossed", type=Path)
    parser.add_argument("--geographic-support", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", default="Arial", help="Installed font family for figure labels.")
    args = parser.parse_args()
    findfont(FontProperties(family=args.font), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": args.font, "font.size": 9, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#787F84", "pdf.fonttype": 42,
    })
    data = read_json(args.demonstrations)
    modes = read_json(args.medieval_modes)
    posterior = read_json(args.posterior) if args.posterior else None
    crossed = read_json(args.crossed) if args.crossed else None
    args.output.mkdir(parents=True, exist_ok=False)
    mannaberg(data, args.output)
    medieval(modes, posterior, crossed, args.output)
    medieval_support(read_json(args.geographic_support), args.output)
    shared_coverage(data, args.output)
    migration(data, args.output)


if __name__ == "__main__":
    main()
