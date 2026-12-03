"""Verifies cell-level score overlap in the matched Swedish medieval comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.check_medieval_measurements import geographic_support, prepare


ROOT = Path(__file__).resolve().parents[1]
ARTICLE = ROOT / "results" / "article"
SCORES = ("direct", "consensus")


def intersection(first, second, quantiles):
    first_lo, first_hi = np.quantile(first, quantiles)
    second_lo, second_hi = np.quantile(second, quantiles)
    return max(first_lo, second_lo), min(first_hi, second_hi)


def centered_scores(data, keep, offset, width):
    members = np.repeat(keep, data["counts"])
    xy = data["xy"][members]
    _, cell = np.unique(
        np.floor((xy - offset) / width).astype(int), axis=0, return_inverse=True
    )
    scores = np.column_stack([data[name][members] for name in SCORES])
    weights = data["weights"][members]
    for region in np.unique(cell):
        rows = cell == region
        scores[rows] -= np.average(scores[rows], axis=0, weights=weights[rows])
    return scores, cell


def summarize(scores, cells, counts, categories, blocks, focal):
    """Assigns each paternal unit one mean score per locality cell."""
    units = np.repeat(np.arange(len(counts)), counts)
    groups = []
    for cell in np.unique(cells):
        group_scores = []
        for category in focal:
            rows = (cells == cell) & (categories[units] == category)
            selected = np.unique(units[rows])
            if len(np.unique(blocks[selected])) < 2:
                break
            group_scores.append(np.array([
                scores[rows & (units == unit)].mean(axis=0) for unit in selected
            ]))
        if len(group_scores) == len(focal):
            groups.append(group_scores)

    summaries = {}
    for column, name in enumerate(SCORES):
        summary = {"eligible_cells": len(groups)}
        for label, quantiles in (("full", (0, 1)), ("middle_80_percent", (0.1, 0.9))):
            spans = []
            for first, second in groups:
                lo, hi = intersection(first[:, column], second[:, column], quantiles)
                spans.append(hi - lo)
            summary[label] = {
                "positive_overlap": sum(bool(span > 0) for span in spans),
                "at_least_one_reference_sd": sum(bool(span >= 1) for span in spans),
            }
        summaries[name] = summary
    return summaries


def calculate(data, reference):
    grids = []
    for grid in reference["grids"]:
        offset = grid["offset_m"]
        _, keep = geographic_support(data, offset)
        counts = data["counts"][keep]
        categories = data["categories"][keep]
        blocks = data["blocks"][keep]
        focal = data["focal_categories"]
        starts = np.r_[0, counts.cumsum()[:-1]]
        designs = []
        for width, reference_name in ((200_000, "baseline"), (100_000, "finer_100km")):
            scores, cells = centered_scores(data, keep, offset, width)
            means = np.add.reduceat(scores, starts, axis=0) / counts[:, None]
            pooled = [
                intersection(column[categories == focal[0]],
                             column[categories == focal[1]], (0.1, 0.9))
                for column in means.T
            ]
            expected = grid[reference_name]
            if len(counts) != expected["fitted_units"] or not np.allclose(
                pooled, expected["score_overlap"], rtol=0, atol=1e-12
            ):
                raise ValueError("Cohort size or pooled ranges differ from the specified comparison")
            designs.append({
                "width_km": width // 1000,
                "pooled_ranges_verified": True,
                **summarize(scores, cells, counts, categories, blocks, focal),
            })
        grids.append({"offset_km": offset // 1000, "designs": designs})
    return {"grids": grids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--measurements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads((ARTICLE / "Medieval_sensitivity_verified.json").read_text(encoding="utf-8"))
    specification = ROOT / "analysis" / "Medieval_validation_specification.json"
    audit, data = prepare(args.source_root, specification, args.measurements)
    if any(reference["inputs"][name] != digest for name, digest in audit["inputs"].items()):
        raise ValueError("Input hashes differ from the matched Swedish comparison")
    result = calculate(data, reference)
    expected = json.loads((ARTICLE / "Medieval_score_overlap.json").read_text(encoding="utf-8"))
    if result != expected:
        raise ValueError("Within-cell counts differ from the published aggregate summary")
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("Verified medieval within-cell score overlap on both grids and at both cell sizes.")


if __name__ == "__main__":
    main()
