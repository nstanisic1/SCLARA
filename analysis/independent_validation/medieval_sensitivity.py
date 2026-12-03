"""Evaluates tar-site omissions and finer geographical adjustment in the fixed medieval cohort."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))

from analysis.audit_medieval_support import unit_coverage
from analysis.check_medieval_measurements import geographic_support, prepare, standardized
from analysis.fit_medieval_comparison import design, focal_contrasts

OFFSETS = (0, 100000)
OMISSIONS = ((), ("L1982:8199",), ("L1940:2245",), ("L1982:8199", "L1940:2245"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_scale(values, reference, weights):
    mean = weights @ reference
    sd = np.sqrt(weights @ (reference - mean) ** 2)
    return (values - mean) / sd


def tar_measurements(measure, source, archive, spec):
    pool_file = archive / "later_pool.json.gz"
    with gzip.open(pool_file, "rt", encoding="utf-8") as stream:
        pool = json.load(stream)
    registry = measure.load_position_streams(source / "data", spec, source / "data/sources/archaeology.zip")
    radii = {(row["latitude"], row["longitude"]): row["radius_m"] for row in registry["positions"].values()}
    definitions = measure.feature_definitions(spec["later"])
    geom = measure.construct(pool, definitions, radii, registry)
    feature = ("Medieval", "tar_kiln")
    column = definitions.index(feature)
    targets = geom["features"][column]["tg"]
    target_sites = np.array([geom["geometry"][i]["site_id"] for i in targets])
    sites = read_json(source / "data/paternal.json")["spatial_positions"]
    positions = np.array([[row["lat"], row["lon"]] for row in sites])
    site_counts = []
    outputs = []
    masks = [~np.isin(target_sites, excluded) for excluded in OMISSIONS]
    for mask in masks:
        retained = set(target_sites[mask])
        groups = {
            row["evidence_group"] for row in pool["rows"]
            if (row["period"], row["feature_id"]) == feature and row["site_id"] in retained
        }
        positions_count = len({pool["sites"][s]["position_group"] for s in retained})
        site_counts.append(dict(sites=len(retained), position_groups=positions_count, source_groups=len(groups)))
    for draw in geom["draws"]:
        distances = measure.distance(positions, draw[targets])
        nearest = np.stack([distances[:, mask].min(axis=1) for mask in masks])
        exponential = np.exp(-nearest / 50)
        gaussian = sum(np.exp(-nearest ** 2 / (2 * h * h)) for h in (50, 75, 100)) / 3
        outputs.append(np.stack((exponential, gaussian), axis=1))
    return column, np.mean(outputs, axis=0), site_counts, hashlib.sha256(pool_file.read_bytes()).hexdigest()


def update_measurements(data, later, column, original, revised, project_later, definitions):
    weights = data["weights"]
    local = data["local"]
    raw = data["measurements"]
    controls = raw["controls"].copy()
    reference_projection = {"recording": raw["recording"]}
    recipe_columns = []
    axes = {
        axis["kernel"]: (recipe, axis) for recipe, axis in enumerate(later["axes"])
        if axis["period"] == "Medieval"
    }
    for i, kernel in enumerate(("exponential", "gaussian")):
        recipe, axis = axes[kernel]
        transform = axis["transform"]
        feature = axis["feature_ids"].index("tar_kiln")
        delta = revised[i] - original[i]
        for kind in ("relative", "opportunity"):
            name = f"{kernel}_{kind}"
            reference_projection[name] = raw[name].copy()
            reference_projection[name][:, column] += delta
        coefficient = transform["coefficient"][feature] / transform["sd"][feature] / transform["balance"][feature]
        scores = raw["scores"][local, recipe]
        recipe_columns.append(fixed_scale(scores + delta[local] * coefficient, scores, weights))
        control_rule = transform["controls"]
        if not control_rule["keep"][-1]:
            raise ValueError("The archived opportunity control is missing")
        controls[recipe, :, -1] += delta / len(axis["feature_ids"]) / control_rule["sd"][-1]
    consensus = fixed_scale(np.mean(recipe_columns, axis=0), data["recipe_scores"].mean(axis=1), weights)
    features = axes["exponential"][1]["feature_ids"]
    base_column = column - features.index("tar_kiln")
    direct_cols = [base_column + features.index(feature) for feature in ("oven_unspecified", "well", "posthole")]
    direct_cols.append(column)
    rel = raw["exponential_relative"][local][:, direct_cols]
    active = standardized(rel, weights)
    direct_reference = active[:, :3].mean(axis=1) - active[:, 3]
    new_tar = fixed_scale(rel[:, 3] + (revised[0] - original[0])[local], rel[:, 3], weights)
    direct = fixed_scale(active[:, :3].mean(axis=1) - new_tar, direct_reference, weights)
    target = data["target"].copy()
    target[:, 3] = revised[0, local]
    medieval_axes = [later["axes"][index] for index, _ in axes.values()]
    projected_scores, projected_controls = project_later(
        reference_projection, medieval_axes, definitions, raw["environment"]
    )
    indices = [index for index, _ in axes.values()]
    original_standardized = [fixed_scale(projected_scores[local, j], raw["scores"][local, index], weights)
                             for j, index in enumerate(indices)]
    projected_consensus = fixed_scale(np.mean(original_standardized, axis=0), data["recipe_scores"].mean(axis=1), weights)
    error = max(float(np.max(np.abs(projected_controls - controls[indices]))),
                float(np.max(np.abs(projected_consensus - consensus))))
    if error > 1e-10:
        raise ValueError("The updated scores and controls do not match the archived projection routine")
    return ({**data, "direct": direct, "consensus": consensus, "target": target,
             "opportunity_reference": raw["controls"][:2, :, -1].mean(axis=0),
             "measurements": {**raw, "controls": controls}}, error)


def support_and_fits(model_type, data, offset, keep, width):
    counts = data["counts"][keep]
    categories = data["categories"][keep]
    blocks = data["blocks"][keep]
    starts = np.r_[0, counts.cumsum()[:-1]]
    members = np.repeat(keep, data["counts"])
    centres = np.add.reduceat(data["xy"][members], starts, axis=0) / counts[:, None]
    cell_ids = np.floor((centres - offset) / width).astype(int)
    _, cell = np.unique(cell_ids, axis=0, return_inverse=True)
    levels = data["levels"]
    focal = data["focal_categories"]
    shared = [c for c in np.unique(cell) if all(len(np.unique(blocks[(cell == c) & (categories == g)])) >= 2 for g in focal)]
    shared_units = np.isin(cell, shared)
    coverage = unit_coverage(data, offset, keep)["focal_near_both_poles"]
    result = {"shared_cells": len(shared), "focal_support": {}}
    models, exposures, region = design(data, offset, keep, cell_width=width)
    unit_means = np.add.reduceat(exposures[:, :2], starts, axis=0) / counts[:, None]
    score_bounds = []
    for group in focal:
        group_mask = categories == group
        in_shared = group_mask & shared_units
        score_bounds.append(np.quantile(unit_means[group_mask], (0.1, 0.9), axis=0))
        result["focal_support"][levels[group]] = {
            **coverage[levels[group]],
            "blocks": len(np.unique(blocks[group_mask])),
            "units_in_shared_cells": int(in_shared.sum()),
            "blocks_in_shared_cells": len(np.unique(blocks[in_shared])),
        }
    bounds = np.array(score_bounds)
    result["score_overlap"] = np.stack((bounds[:, 0].max(axis=0), bounds[:, 1].min(axis=0)), axis=1).tolist()
    result["locality_cells"] = len(np.unique(region))
    result["fitted_units"] = int(keep.sum())
    if not shared:
        result["status"] = "No same-cell focal block overlap"
        return result
    result["fits"] = {}
    for name in ("direct", "profile"):
        x, scales, terms = models[name]
        try:
            fit = model_type(x, categories, counts, scales, len(levels)).optimize()
        except (ValueError, ArithmeticError, RuntimeError, AssertionError) as error:
            result["fits"][name] = {"status": "Optimization failed", "exception": type(error).__name__}
            continue
        result["fits"][name] = {
            "contrasts": focal_contrasts(fit["mode"], fit["covariance"], x.shape[1], len(levels), focal, terms),
            "maximum_absolute_gradient": fit["gradient"],
            "minimum_curvature": fit["curvature"],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=WORK.parent / "results" / "article" / "Medieval_comparison_modes.json")
    parser.add_argument("--support", type=Path, default=WORK.parent / "results" / "article" / "Medieval_archaeological_support.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from analysis import measure
    from analysis.model import LabelMixture

    audit, data = prepare(args.source, WORK / "Medieval_validation_specification.json", args.measurements)
    spec = read_json(args.source / "analysis/specification.json")
    definitions = measure.feature_definitions(spec["later"])
    column, targets, counts, pool_hash = tar_measurements(measure, args.source, args.measurements, spec)
    archived = np.stack([
        (data["measurements"][f"{kernel}_relative"][:, column]
         + data["measurements"][f"{kernel}_opportunity"][:, column]) / 2
        for kernel in ("exponential", "gaussian")
    ])
    error = float(np.max(np.abs(targets[0] - archived)))
    if error > 1e-10:
        raise ValueError("Baseline tar proximities differ from the archived measurements")
    reference = read_json(args.reference)
    original_pool = read_json(args.support)["inputs"]["later_source_pool"]
    if audit["inputs"] != reference["input_hashes"] or pool_hash != original_pool:
        raise ValueError("A sensitivity input differs from the verified source archive")
    report = {
        "inputs": {**audit["inputs"], "later_source_pool": pool_hash},
        "baseline_maximum_tar_difference": error,
        "specification_sha256": hashlib.sha256(Path(__file__).with_name("Specification.md").read_bytes()).hexdigest(),
        "grids": [],
    }
    for offset, expected in zip(OFFSETS, reference["grids"], strict=True):
        _, keep = geographic_support(data, offset)
        baseline = support_and_fits(LabelMixture, data, offset, keep, 200000)
        maximum_fit_error = 0.0
        for model in ("direct", "profile"):
            truth = next(iter(expected["fits"][model]["contrasts"].values()))
            fit = next(iter(baseline["fits"][model]["contrasts"].values()))
            maximum_fit_error = max(maximum_fit_error, abs(truth["mode"] - fit["mode"]),
                                    *np.abs(np.asarray(truth["approximate_interval_95"]) - fit["approximate_interval_95"]))
        if maximum_fit_error > 1e-7:
            raise ValueError("Baseline estimates and interval endpoints differ from the archived results")
        results = []
        for omitted, altered, support in zip(OMISSIONS[1:], targets[1:], counts[1:], strict=True):
            entry = {"omitted_tar_sites": list(omitted), "archaeological_support": support}
            if support["position_groups"] < 5 or support["source_groups"] < 3:
                entry["status"] = "Below the specified archaeological support threshold"
            else:
                variant, projection_error = update_measurements(
                    data, spec["later"], column, archived, altered, measure.project_later, definitions
                )
                entry["maximum_projection_error"] = projection_error
                entry.update(support_and_fits(LabelMixture, variant, offset, keep, 200000))
            results.append(entry)
        fine = support_and_fits(LabelMixture, data, offset, keep, 100000)
        report["grids"].append({
            "offset_m": offset, "baseline_maximum_fit_error": maximum_fit_error,
            "baseline": baseline, "tar_site_omissions": results, "finer_100km": fine,
        })
        print(f"Verified and completed grid offset {offset} m", flush=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
