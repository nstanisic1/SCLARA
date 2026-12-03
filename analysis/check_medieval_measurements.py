"""Verifies the archived medieval feature calculations before fitting lineage contrasts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def standardized(values, weights):
    centered = values - weights @ values
    scale = np.sqrt(weights @ (centered ** 2))
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("A score has no usable variation")
    return centered / scale


def prepare(source_root, working_spec, measurements_root=None):
    archive = measurements_root or source_root / "measurements"
    inputs = {
        "source_specification": source_root / "analysis" / "specification.json",
        "measurements": archive / "later_0km.npz",
        "cohort": archive / "later_cohort.npz",
        "geography": archive / "common_cohort.npz",
        "support": archive / "later_support.json",
    }
    source = read_json(inputs["source_specification"])["later"]
    profiles = list(enumerate(source["axes"]))
    feature_order = []
    for period, *_ in source["periods"]:
        ordered = [axis["feature_ids"] for _, axis in profiles if axis["period"] == period]
        if not ordered or any(features != ordered[0] for features in ordered):
            raise ValueError("The retained feature orders disagree")
        feature_order.extend((period, feature) for feature in ordered[0])

    with np.load(inputs["cohort"], allow_pickle=False) as rows:
        counts = rows["counts"]
        local = rows["local_index"]
        categories = rows["category"]
        blocks = rows["blocks"]
    with np.load(inputs["geography"], allow_pickle=False) as geography:
        xy = geography["xy"][local]
    with np.load(inputs["measurements"], allow_pickle=False) as data:
        measurements = {name: data[name] for name in data.files}
    if counts.sum() != len(local) or len(counts) != len(categories):
        raise ValueError("Archived cohort and locality indices differ")
    weights = np.repeat(1 / counts, counts) / len(counts)
    inputs["comparison_specification"] = working_spec
    spec = read_json(working_spec)
    feature_rule = spec["focal_profile"]
    positive = feature_rule["positive_indicators"]
    negative = feature_rule["negative_indicator"]
    feature_report = []
    for index, axis in profiles:
        if axis["period"] != "Medieval":
            continue
        names = axis["feature_ids"]
        structure = dict(zip(names, axis["structure"], strict=True))
        if any(structure[name] <= 0 for name in positive) or min(structure, key=structure.get) != negative:
            raise ValueError("A retained recipe fails the declared profile content rule")
        columns = [feature_order.index(("Medieval", name)) for name in names]
        raw = measurements[f"{axis['kernel']}_relative"][:, columns]
        transform = axis["transform"]
        reconstructed = (
            (raw - np.asarray(transform["center"]))
            / np.asarray(transform["sd"])
            / np.asarray(transform["balance"])
        ) @ np.asarray(transform["coefficient"])
        error = np.max(np.abs(reconstructed - measurements["scores"][:, index]))
        if error > 1e-10:
            raise ValueError("A retained profile does not reproduce from the source measurements")
        feature_report.append(
            {
                "index": index,
                "kernel": axis["kernel"],
                "axis_id": axis["axis_id"],
                "all_feature_correlations": structure,
                "maximum_score_reconstruction_error": float(error),
            }
        )
    if {row["kernel"] for row in feature_report} != {"exponential", "gaussian"} or len(feature_report) != 2:
        raise ValueError("Expected one eligible recipe per kernel")
    indices = [row["index"] for row in feature_report]
    recipe_scores = standardized(measurements["scores"][local][:, indices], weights)
    consensus = standardized(recipe_scores.mean(axis=1), weights)
    core = [
        feature_order.index(("Medieval", name))
        for name in positive + [negative, "charcoal_pit", "charcoal_platform"]
    ]
    relative = measurements["exponential_relative"][local][:, core]
    target = (relative + measurements["exponential_opportunity"][local][:, core]) / 2
    features = standardized(relative, weights)
    direct = standardized(features[:, :3].mean(axis=1) - features[:, 3], weights)
    charcoal = standardized(features[:, 4:].mean(axis=1), weights)
    levels = source["design"]["categories"]
    return (
        {
            "inputs": {
                key: hashlib.sha256(path.read_bytes()).hexdigest()
                for key, path in inputs.items()
            },
            "profile_recipes": feature_report,
            "consensus_information": {
                "recipe_correlation": float(weights @ (recipe_scores[:, 0] * recipe_scores[:, 1])),
                "recipe_fraction_explained": ((recipe_scores.T @ (weights * consensus)) ** 2).tolist(),
            },
            "direct_profile_correlation": float(weights @ (direct * consensus)),
            "charcoal_profile_correlation": float(weights @ (charcoal * consensus)),
            "archaeological_support": [
                {
                    key: row[key]
                    for key in (
                        "feature_id", "sites", "positions", "source_groups",
                        "counties", "largest_county_share",
                    )
                }
                for row in read_json(inputs["support"])["support"]
                if row["period_id"] == "Medieval"
                and row["feature_id"] in positive + [negative, "charcoal_pit", "charcoal_platform"]
            ],
            "units": len(counts),
            "locality_rows": len(local),
            "distinct_positions": int(len(np.unique(local))),
        },
        {
            "counts": counts,
            "local": local,
            "categories": categories,
            "levels": levels,
            "blocks": blocks,
            "weights": weights,
            "xy": xy,
            "target": target,
            "recipe_scores": recipe_scores,
            "consensus": consensus,
            "direct": direct,
            "charcoal": charcoal,
            "measurements": measurements,
            "focal_categories": [levels.index(name) for name in spec["focal_lineages"]],
        },
    )


def geographic_support(data, offset):
    counts = data["counts"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    categories = data["categories"]
    unit_centres = np.add.reduceat(data["xy"], starts, axis=0) / counts[:, None]
    unit_cells = np.floor((unit_centres - offset) / 200000).astype(int)
    locality_cells = np.floor((data["xy"] - offset) / 200000).astype(int)
    cells, index = np.unique(unit_cells, axis=0, return_inverse=True)
    included = []
    for region in range(len(cells)):
        members = index == region
        if all(
            len(np.unique(data["blocks"][members & (categories == category)])) >= 2
            for category in data["focal_categories"]
        ):
            included.append(region)
    keep = np.isin(index, included)
    if not np.any(keep):
        raise ValueError("The fixed grid contains no supported focal comparison")
    crossings = np.any(locality_cells != np.repeat(unit_cells, counts, axis=0), axis=1)
    target = data["target"]
    near = np.exp(-75 / 50)
    has_poles = (target[:, :3].max(axis=1) >= near) & (target[:, 3] >= near)
    both = np.add.reduceat(has_poles, starts) > 0
    summaries = {}
    for category in data["focal_categories"]:
        members = keep & (categories == category)
        summaries[data["levels"][category]] = {
            "units": int(members.sum()),
            "proxy_blocks": int(len(np.unique(data["blocks"][members]))),
            "units_with_both_poles": int((members & both).sum()),
        }
    units = np.repeat(keep, counts)
    weights = data["weights"][units]
    weights = weights / weights.sum()
    scores = standardized(data["recipe_scores"][units], weights)
    return {
        "offset_metres": offset,
        "shared_cells": len(included),
        "units": int(keep.sum()),
        "locality_rows": int(units.sum()),
        "cross_cell_units": int((keep & (np.add.reduceat(crossings, starts) > 0)).sum()),
        "focal_lineage_support": summaries,
        "recipe_correlation_on_matched_support": float(weights @ (scores[:, 0] * scores[:, 1])),
    }, keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--measurements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    specification = Path(__file__).with_name("Medieval_validation_specification.json")
    report, data = prepare(args.source_root, specification, args.measurements)
    report["geographic_support"] = [geographic_support(data, offset)[0] for offset in (0, 100000)]
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
