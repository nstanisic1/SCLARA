"""Rescales the archived direct-score slope to the median shared within-cell range."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys



def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def direct_score_widths(data, offset, overlap):
    import numpy as np
    from analysis.audit_medieval_score_overlap import centered_scores, intersection
    from analysis.check_medieval_measurements import geographic_support

    _, keep = geographic_support(data, offset)
    scores, cells = centered_scores(data, keep, offset, 200_000)
    counts = data["counts"][keep]
    categories = data["categories"][keep]
    blocks = data["blocks"][keep]
    units = np.repeat(np.arange(len(counts)), counts)
    spans = []
    for cell in np.unique(cells):
        groups = []
        for category in data["focal_categories"]:
            rows = (cells == cell) & (categories[units] == category)
            represented = np.unique(units[rows])
            if len(np.unique(blocks[represented])) < 2:
                break
            groups.append([float(scores[rows & (units == unit), 0].mean()) for unit in represented])
        if len(groups) == 2:
            lo, hi = intersection(*groups, (0.1, 0.9))
            spans.append(float(max(0, hi - lo)))

    recorded = overlap["middle_80_percent"]
    if (len(spans), sum(value > 0 for value in spans), sum(value >= 1 for value in spans)) != (
        overlap["eligible_cells"], recorded["positive_overlap"], recorded["at_least_one_reference_sd"]
    ):
        raise ValueError("Locality overlap counts differ from the specified comparison")
    return spans


def estimate_at_width(contrast, width):
    return {
        "odds_ratio": math.exp(width * contrast["mode"]),
        "approximate_interval_95": [math.exp(width * value) for value in contrast["approximate_interval_95"]],
    }


def check_public_results():
    folder = Path(__file__).resolve().parent
    effects = read_json(folder / "Medieval_shared_range_effects.json")
    for filename, expected in effects["aggregate_reference_sha256"].items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Aggregate input differs from archived reference: {filename}")
    modes = read_json(folder / "Medieval_comparison_modes.json")["grids"]
    overlaps = read_json(folder / "Medieval_score_overlap.json")["grids"]
    for estimate in effects["grids"]:
        offset = estimate["grid_offset_km"]
        model = next(item for item in modes if item["support"]["offset_metres"] == offset * 1000)
        grid = next(item for item in overlaps if item["offset_km"] == offset)
        design = next(item for item in grid["designs"] if item["width_km"] == 200)["direct"]
        direct = model["fits"]["direct"]["contrasts"]["direct"]
        if direct != estimate["direct_conditional_estimate"]:
            raise ValueError(f"Direct coefficient differs on grid {offset}")
        if design["eligible_cells"] != estimate["eligible_locality_cells"]:
            raise ValueError(f"Eligible cell count differs on grid {offset}")
        central = design["middle_80_percent"]
        if (central["positive_overlap"], central["at_least_one_reference_sd"]) != (
            estimate["positive_shared_range_cells"], estimate["cells_with_at_least_one_reference_sd"]
        ):
            raise ValueError(f"Shared-range counts differ on grid {offset}")
        width = estimate["median_shared_direct_score_width_reference_sd"]
        for key, delta in [("odds_at_median_shared_width", width), ("odds_at_one_reference_sd", 1.0)]:
            transformed = estimate_at_width(direct, delta)
            archived = estimate[key]
            actual = [transformed["odds_ratio"], *transformed["approximate_interval_95"]]
            expected = [archived["odds_ratio"], *archived["approximate_interval_95"]]
            if not all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(actual, expected, strict=True)):
                raise ValueError(f"Odds transformation differs for {key} on grid {offset}")
        result = estimate["odds_at_median_shared_width"]
        lo, hi = result["approximate_interval_95"]
        print(f"Grid offset {offset} km, width {width:.3f}, odds ratio {result['odds_ratio']:.2f} ({lo:.2f}–{hi:.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-public", action="store_true", help="Check the archived odds transformation using the public aggregate files.")
    for name in ("code", "measurements", "output"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    inputs = (args.code, args.measurements, args.output)
    if args.check_public:
        if any(inputs):
            parser.error("--check-public uses the adjacent aggregate files and takes no other options")
        check_public_results()
        return
    if not all(inputs):
        parser.error("the controlled calculation requires --code, --measurements and --output")
    import numpy as np
    code = args.code.resolve()
    sys.path.insert(0, str(code))
    from analysis.check_medieval_measurements import prepare

    sources = code / "results" / "article"
    modes_path = sources / "Medieval_comparison_modes.json"
    overlap_path = sources / "Medieval_score_overlap.json"
    fits = read_json(modes_path)
    overlap = read_json(overlap_path)
    audit, data = prepare(code, code / "analysis" / "Medieval_validation_specification.json", args.measurements)
    if audit["inputs"] != fits["input_hashes"]:
        raise ValueError("Measurements or specifications differ from the fitted comparison")
    grids = []
    for grid, recorded in zip(fits["grids"], overlap["grids"], strict=True):
        offset = grid["support"]["offset_metres"]
        if offset != recorded["offset_km"] * 1000:
            raise ValueError("Archived grid offsets differ")
        expected = next(design["direct"] for design in recorded["designs"] if design["width_km"] == 200)
        spans = direct_score_widths(data, offset, expected)
        width = float(np.median(spans))
        direct = grid["fits"]["direct"]["contrasts"]["direct"]
        consensus = grid["fits"]["profile"]["contrasts"]["consensus"]
        grids.append({
            "grid_offset_km": offset // 1000,
            "cell_width_km": 200,
            "eligible_locality_cells": len(spans),
            "positive_shared_range_cells": sum(value > 0 for value in spans),
            "cells_with_at_least_one_reference_sd": sum(value >= 1 for value in spans),
            "median_shared_direct_score_width_reference_sd": width,
            "cells_with_shared_range_at_least_median": sum(value >= width for value in spans),
            "direct_conditional_estimate": direct,
            "consensus_conditional_estimate": consensus,
            "odds_at_median_shared_width": estimate_at_width(direct, width),
            "odds_at_one_reference_sd": estimate_at_width(direct, 1),
        })
    result = {
        "quantity": "U106 relative to Z284 odds ratio for two otherwise comparable localities",
        "scope": "Transformations of existing conditional estimates. The approximate intervals condition on the observed widths.",
        "width_rule": (
            'Each paternal unit contributes a mean direct score within a locality cell. Eligible cells contain at least two broader paternal blocks per focal lineage. Shared width is the intersection of their 10th-to-90th percentile score ranges, with disjoint ranges assigned width zero. Eligible cells receive equal weight.'
        ),
        "input_hashes": audit["inputs"],
        "aggregate_reference_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (modes_path, overlap_path)
        },
        "grids": grids,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
