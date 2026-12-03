"""Fits the fixed Swedish medieval comparison on two geographic grids."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import norm

from analysis.check_medieval_measurements import geographic_support, prepare
from analysis.prediction import conditional_pair_scores


def contrast_vector(columns, levels, focal, position):
    vector = np.zeros((levels, columns))
    vector[focal[0], position] = 1
    vector[focal[1], position] = -1
    return vector[1:].ravel()


def design(data, offset, keep, *, cell_width=200000):
    selected = np.repeat(keep, data["counts"])
    local = data["local"][selected]
    weight = data["weights"][selected]
    xy = data["xy"][selected]
    cells, region = np.unique(
        np.floor((xy - offset) / cell_width).astype(int), axis=0, return_inverse=True
    )
    # Both archived recipes use the same environment and recording columns.
    inherited = data["measurements"]["controls"][:2, local]
    if not np.allclose(inherited[0, :, :-1], inherited[1, :, :-1], rtol=0, atol=1e-12):
        raise ValueError("Nuisance covariates other than mapped opportunity differ between the two measurements")
    opportunity = inherited[:, :, -1].mean(axis=0)
    reference = data.get("opportunity_reference")
    if reference is None:
        reference = opportunity
    else:
        reference = np.asarray(reference, dtype=float)
        if reference.shape != (data["measurements"]["controls"].shape[1],):
            raise ValueError("The opportunity reference must cover every measured locality")
        reference = reference[local]
    if not np.isfinite(reference).all():
        raise ValueError("The opportunity reference must be finite")
    mean = np.average(reference, weights=weight)
    scale = np.sqrt(np.average((reference - mean) ** 2, weights=weight))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The opportunity reference has no finite positive variation")
    exposure = np.column_stack([data[name][selected] for name in ("direct", "consensus", "charcoal")])
    cell_weight = np.bincount(region, weights=weight)
    cell_exposure = np.vstack([
        np.bincount(region, weights=weight * item) / cell_weight for item in exposure.T
    ]).T
    exposure -= cell_exposure[region]
    nuisance = np.column_stack([inherited[0, :, :-1], (opportunity - mean) / scale])
    indicators = helmert(len(cells), full=False).T[region]
    baseline = np.column_stack([nuisance, indicators])
    base_scales = [2] + [0.5] * (nuisance.shape[1] - 1) + [2] * indicators.shape[1]
    return {
        "baseline": (baseline, base_scales, []),
        "direct": (np.column_stack([baseline, exposure[:, 0]]), base_scales + [1], ["direct"]),
        "profile": (np.column_stack([baseline, exposure[:, 1]]), base_scales + [1], ["consensus"]),
        "joint": (
            np.column_stack([baseline, exposure[:, 1:]]), base_scales + [1, 1],
            ["consensus", "charcoal"],
        ),
    }, exposure, region


def focal_contrasts(mode, covariance, columns, levels, focal, terms):
    intervals = {}
    for position, term in enumerate(terms, start=columns - len(terms)):
        vector = contrast_vector(columns, levels, focal, position)
        coefficient = float(vector @ mode)
        standard_error = float(np.sqrt(vector @ covariance @ vector))
        width = float(norm.ppf(0.975) * standard_error)
        intervals[term] = {
            "mode": coefficient,
            "standard_error": standard_error,
            "approximate_interval_95": [coefficient - width, coefficient + width],
        }
    return intervals


def grouped_predictions(model_type, models, categories, counts, blocks, n_levels, focal):
    _, block_index = np.unique(blocks, return_inverse=True)
    n_blocks = int(block_index.max()) + 1
    # Whole-block allocation to five folds balances their total sample sizes.
    rng = np.random.default_rng(2026111919)
    order = rng.permutation(n_blocks)
    sizes = np.bincount(block_index)
    order = order[np.argsort(-sizes[order], kind="stable")]
    mass = np.zeros(5, dtype=int)
    fold_by_block = np.empty(n_blocks, dtype=int)
    for block in order:
        fold = int(np.argmin(mass))
        fold_by_block[block] = fold
        mass[fold] += sizes[block]
    folds = fold_by_block[block_index]
    losses = {}
    probabilities = {}
    for key, (x, scales, _) in models.items():
        unit_loss = np.full(len(categories), np.nan)
        unit_probability = np.full((len(categories), n_levels), np.nan)
        for fold in range(5):
            test = folds == fold
            train_rows = np.repeat(~test, counts)
            test_rows = ~train_rows
            model = model_type(x[train_rows], categories[~test], counts[~test], scales, n_levels)
            fit = model.optimize()
            logits = x[test_rows] @ fit["mode"].reshape(n_levels - 1, x.shape[1]).T
            probability = softmax(np.column_stack([np.zeros(len(logits)), logits]), axis=1)
            observed = probability[np.arange(len(logits)), np.repeat(categories[test], counts[test])]
            starts = np.r_[0, np.cumsum(counts[test])[:-1]]
            unit_loss[test] = -np.log(np.add.reduceat(observed, starts) / counts[test])
            unit_probability[test] = np.add.reduceat(probability, starts, axis=0) / counts[test, None]
        if not np.all(np.isfinite(unit_loss)):
            raise ValueError("The held-out model left an unscored unit")
        losses[key] = unit_loss
        probabilities[key] = unit_probability
    denominator = np.bincount(block_index)
    comparisons = {}
    for key, values in losses.items():
        differences = values - losses["baseline"]
        block_mean = np.bincount(block_index, weights=differences) / denominator
        comparisons[key] = {
            "mean_unit_log_loss": float(values.mean()),
            "equal_block_log_loss_change_from_baseline": float(block_mean.mean()),
            "blocks_with_lower_loss": int((block_mean < 0).sum()),
            "block_change_10_50_90_percentiles": np.quantile(block_mean, [0.1, 0.5, 0.9]).tolist(),
        }
    return {
        "fold_unit_counts": mass.tolist(), "proxy_blocks": n_blocks, "models": comparisons,
        "conditional_pair": conditional_pair_scores(probabilities, categories, blocks, focal),
    }


def reweight_dependence(model_type, data, keep, offset, models, modes):
    counts = data["counts"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    centers = np.add.reduceat(data["xy"], starts, axis=0) / counts[:, None]
    _, cells = np.unique(
        np.floor((centers[keep] - offset) / 200000).astype(int),
        axis=0, return_inverse=True,
    )
    _, blocks = np.unique(data["blocks"][keep], return_inverse=True)
    return reweight_models(model_type, data["categories"][keep], counts[keep],
                           len(data["levels"]), data["focal_categories"], blocks, cells,
                           models, modes)


def conditional_mode_diagnostics(model, coefficients):
    """Evaluates finite values, stationarity and positive local curvature."""
    try:
        point = np.asarray(coefficients, dtype=float)
        value, gradient, information = model.evaluate(point, hessian=True)
        finite = bool(np.isfinite(point).all() and np.isfinite(value)
                      and np.isfinite(gradient).all() and np.isfinite(information).all())
        if not finite:
            raise ValueError("Nonfinite conditional-mode evaluation")
        maximum = float(np.abs(gradient).max())
        minimum = float(np.linalg.eigvalsh(information).min())
        if not (np.isfinite(maximum) and np.isfinite(minimum)):
            raise ValueError("Nonfinite conditional-mode diagnostic")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return {"finite": False, "maximum_absolute_gradient": None,
                "minimum_curvature": None, "accepted": False}
    return {"finite": True, "maximum_absolute_gradient": maximum,
            "minimum_curvature": minimum,
            "accepted": bool(maximum < 1e-5 and minimum > 0)}


def reweight_models(model_type, categories, counts, levels, focal, blocks, cells, models, modes):
    """Replays the fixed crossed weights from the two ordered unit-group codes."""
    block_weights = np.random.default_rng(2026110782).exponential(size=(399, int(blocks.max()) + 1))
    cell_weights = np.random.default_rng(2026110783).exponential(size=(399, int(cells.max()) + 1))
    weights = block_weights[:, blocks] * cell_weights[:, cells]
    weights /= weights.mean(axis=1, keepdims=True)
    results = {}
    for key, (x, scales, terms) in models.items():
        if not terms:
            continue
        directions = np.array([
            contrast_vector(x.shape[1], levels, focal, position)
            for position in range(x.shape[1] - len(terms), x.shape[1])
        ])
        draws = []
        failed = []
        diagnostics = []
        for i, weight in enumerate(weights):
            model = model_type(x, categories, counts, scales, levels, weight)
            fit = minimize(
                model.evaluate,
                modes[key],
                jac=True,
                method="BFGS",
                options={"gtol": 1e-8, "maxiter": 1000},
            )
            diagnostic = conditional_mode_diagnostics(model, fit.x)
            diagnostics.append({"replicate": i, **diagnostic})
            if diagnostic["accepted"]:
                draws.append((directions @ fit.x).tolist())
            else:
                failed.append(i)
        if not draws:
            raise ValueError(f"All {key} reweightings failed; attempts={len(weights)}; "
                             f"failed_replicates={failed}")
        values = np.asarray(draws)
        results[key] = {
            "attempts": len(weights),
            "retained": len(draws),
            "failed_replicates": failed,
            "fit_diagnostics": diagnostics,
            "terms": {
                term: {
                    "quantiles_025_50_975": np.quantile(column, [0.025, 0.5, 0.975]).tolist(),
                    "positive_modes": int((column > 0).sum()),
                }
                for term, column in zip(terms, values.T, strict=True)
            },
        }
    return results


def fit_grid(model_type, data, offset, run_predictions, posterior_jobs, crossed):
    support, keep = geographic_support(data, offset)
    models, exposure, region = design(data, offset, keep)
    counts = data["counts"][keep]
    categories = data["categories"][keep]
    blocks = data["blocks"][keep]
    n_levels = len(data["levels"])
    focal = data["focal_categories"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    unit_means = np.add.reduceat(exposure, starts, axis=0) / counts[:, None]
    bounds = np.array([np.quantile(unit_means[categories == group], [0.1, 0.9], axis=0) for group in focal])
    ranges = np.column_stack([bounds[:, 0].max(axis=0), bounds[:, 1].min(axis=0)])
    weights = np.repeat(1 / counts, counts) / len(counts)
    centered = exposure - weights @ exposure
    covariance = centered.T @ (weights[:, None] * centered)
    dependence = covariance / np.sqrt(np.outer(covariance.diagonal(), covariance.diagonal()))
    results = {}
    modes = {}
    for key, (x, scales, terms) in models.items():
        model = model_type(x, categories, counts, scales, n_levels)
        fit = model.optimize()
        modes[key] = fit["mode"]
        results[key] = {
            "contrasts": focal_contrasts(fit["mode"], fit["covariance"], x.shape[1], n_levels, focal, terms),
            "objective": fit["objective"],
            "maximum_absolute_gradient": fit["gradient"],
            "minimum_curvature": fit["curvature"],
            "iterations": fit["iterations"],
        }
        if posterior_jobs is not None and key in {"profile", "joint"}:
            seed = 2026111920 + 2 * (offset != 0) + (key == "joint")
            generator = np.random.default_rng(seed)
            points = [np.zeros(len(fit["mode"])), fit["mode"], fit["mode"] + generator.normal(0, 0.025, len(fit["mode"]))]
            density_checks = []
            for point in points:
                value, gradient = model.evaluate(point)
                density_checks.append({"v": point.tolist(), "log_density": -value, "gradient": (-gradient).tolist()})
            vectors = {
                term: contrast_vector(x.shape[1], n_levels, focal, position).tolist()
                for position, term in enumerate(terms, start=x.shape[1] - len(terms))
            }
            posterior_jobs[f"medieval_{key}_{offset}"] = {
                "scope": "Swedish medieval matched geographic comparison",
                "x": x.tolist(),
                "y": categories.tolist(),
                "counts": counts.tolist(),
                "starts": starts.tolist(),
                "scales": scales,
                "categories": data["levels"],
                "contrasts": vectors,
                "density_checks": density_checks,
                "seed": seed,
            }
    return {
        "support": support,
        "centre_rule": "Locality-level cells with equal total weights per paternal unit",
        "locality_cells": int(len(np.unique(region))),
        "predictor_order": ["direct", "consensus", "charcoal"],
        "within_cell_predictor_correlations": dependence.tolist(),
        "intersection_of_focal_unit_score_ranges_10_90": ranges.tolist(),
        "fits": results,
        "crossed_dependence": reweight_dependence(model_type, data, keep, offset, models, modes)
        if crossed else None,
        "grouped_predictions": grouped_predictions(model_type, models, categories, counts, blocks, n_levels, focal)
        if run_predictions else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--measurements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grouped-predictions", action="store_true")
    parser.add_argument("--crossed-dependence", action="store_true")
    parser.add_argument("--posterior-design", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))
    from analysis.model import LabelMixture

    specification = Path(__file__).with_name("Medieval_validation_specification.json")
    audit, data = prepare(args.source_root, specification, args.measurements)
    model_path = args.source_root / "analysis" / "model.py"
    posterior_jobs = {} if args.posterior_design else None
    output = {
        "method": "Conditional posterior modes and local inverse-Hessian intervals",
        "contrast": "R1b-U106 minus R1a-Z284",
        "input_hashes": audit["inputs"],
        "model_code_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "grids": [
            fit_grid(LabelMixture, data, offset, args.grouped_predictions, posterior_jobs, args.crossed_dependence)
            for offset in (0, 100000)
        ],
    }
    if posterior_jobs is not None:
        export_posterior_design(args.posterior_design, posterior_jobs, specification, model_path.parent)
    with args.output.open("x", encoding="utf-8", newline="\n") as report:
        json.dump(output, report, ensure_ascii=False, indent=2)
        report.write("\n")


def export_posterior_design(output, jobs, specification, analysis_path):
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(specification, output / "specification.json")
    for name in ("mixture.stan", "sample.R"):
        shutil.copyfile(analysis_path / name, output / name)
    (output / "designs.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    frozen = {
        f"{key}_sha256": hashlib.sha256((output / name).read_bytes()).hexdigest()
        for key, name in (
            ("specification", "specification.json"),
            ("designs", "designs.json"),
            ("stan", "mixture.stan"),
        )
    }
    (output / "design_freeze.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
