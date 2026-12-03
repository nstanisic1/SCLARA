"""Prepares an exact Swedish comparison for local, controlled verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from analysis.check_medieval_measurements import geographic_support, prepare
from analysis.fit_medieval_comparison import design, focal_contrasts, grouped_predictions, reweight_models


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_case(data, offset, path):
    _, keep = geographic_support(data, offset)
    models, _, _ = design(data, offset, keep)
    counts = data["counts"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    centroids = np.add.reduceat(data["xy"], starts, axis=0) / counts[:, None]
    cell = np.floor((centroids[keep] - offset) / 200000).astype(int)
    _, cell_code = np.unique(cell, axis=0, return_inverse=True)
    _, proxy_code = np.unique(data["blocks"][keep], return_inverse=True)
    entries = {
        "observed_categories": data["categories"][keep],
        "locality_counts": counts[keep],
        "proxy_block_codes": proxy_code,
        "geographic_weight_codes": cell_code,
        "category_labels": np.array(data["levels"]),
        "focal_category_indices": np.array(data["focal_categories"]),
    }
    for name, (matrix, scales, terms) in models.items():
        entries[f"{name}_matrix"] = matrix
        entries[f"{name}_scales"] = np.array(scales)
        entries[f"{name}_terms"] = np.array(terms, dtype="U12")
    np.savez_compressed(path, **entries)


def verify_case(path, expected, model_type, *, replay_crossed=False):
    with np.load(path, allow_pickle=False) as values:
        counts = values["locality_counts"]
        categories = values["observed_categories"]
        blocks = values["proxy_block_codes"]
        levels = len(values["category_labels"])
        focal = values["focal_category_indices"]
        cells = values["geographic_weight_codes"]
        models = {
            name: (values[f"{name}_matrix"], values[f"{name}_scales"], values[f"{name}_terms"].tolist())
            for name in ("baseline", "direct", "profile", "joint")
        }
    predicted = grouped_predictions(model_type, models, categories, counts, blocks, levels, focal)
    pair = predicted["conditional_pair"]
    prior_pair = expected["grouped_predictions"]["conditional_pair"]
    for field in ("positive_category", "negative_category", "units", "proxy_blocks"):
        if pair[field] != prior_pair[field]:
            raise ValueError(f"Conditional-pair prediction support differs for {field}")
    max_pair_error = max(
        abs(value - prior_pair["models"][model][metric])
        for model, metrics in pair["models"].items()
        for metric, value in metrics.items()
    )
    if max_pair_error > 1e-7:
        raise ValueError("Conditional-pair prediction scores differ from the retained results")
    max_mode_error = 0.0
    max_loss_error = 0.0
    modes = {}
    for name, (matrix, scales, terms) in models.items():
        fitted = model_type(matrix, categories, counts, scales, levels).optimize()
        modes[name] = fitted["mode"]
        result = focal_contrasts(fitted["mode"], fitted["covariance"], matrix.shape[1], levels,
                                 focal, terms)
        for term, estimate in result.items():
            prior = expected["fits"][name]["contrasts"][term]
            delta = abs(estimate["mode"] - prior["mode"])
            max_mode_error = max(max_mode_error, delta)
            np.testing.assert_allclose(estimate["approximate_interval_95"],
                                       prior["approximate_interval_95"], rtol=0, atol=1e-7)
        old_loss = expected["grouped_predictions"]["models"][name]["mean_unit_log_loss"]
        new_loss = predicted["models"][name]["mean_unit_log_loss"]
        max_loss_error = max(max_loss_error, abs(old_loss - new_loss))
    if max(max_mode_error, max_loss_error) > 1e-7:
        raise ValueError("Protected comparison does not reproduce the retained numerical results")
    report = {
        "units": int(len(counts)),
        "origin_rows": int(counts.sum()),
        "largest_mode_difference": max_mode_error,
        "largest_held_out_log_loss_difference": max_loss_error,
        "largest_conditional_pair_score_difference": float(max_pair_error),
    }
    if replay_crossed:
        for codes in (blocks, cells):
            if codes.shape != counts.shape or not np.array_equal(
                    np.unique(codes), np.arange(int(codes.max()) + 1)):
                raise ValueError("Crossed reweighting needs ordered, contiguous unit group codes")
        report["crossed_dependence"] = reweight_models(
            model_type, categories, counts, levels, focal, blocks, cells, models, modes
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Analysis code root, with private inputs only when preparing designs.")
    parser.add_argument("--measurements", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path, help="Verify existing controlled designs.")
    parser.add_argument("--crossed-output", type=Path,
                        help="Replay crossed group weights on controlled numerical designs.")
    args = parser.parse_args()
    if args.crossed_output and not args.verify:
        parser.error("--crossed-output requires --verify with an existing controlled design")
    sys.path.insert(0, str(args.source_root.resolve()))
    from analysis.model import LabelMixture

    source_path = args.source_root / "analysis" / "model.py"
    previous = json.loads(args.reference.read_text(encoding="utf-8"))
    if previous["model_code_sha256"] != file_hash(source_path):
        raise ValueError("The controlled verifier needs the same likelihood as the retained fits")
    if args.verify:
        receipt = json.loads((args.verify / "verification.json").read_text(encoding="utf-8"))
        if receipt["inputs"] != previous["input_hashes"] or receipt["model_sha256"] != file_hash(source_path):
            raise ValueError("Controlled source versions differ from the reference")
        verified = []
        crossed = []
        for retained, case in zip(previous["grids"], receipt["cases"], strict=True):
            name = f'medieval_grid_{retained["support"]["offset_metres"]}.npz'
            path = args.verify / name
            if case["file"] != name or case["sha256"] != file_hash(path):
                raise ValueError(f"Unexpected controlled design for {name}")
            result = verify_case(path, retained, LabelMixture, replay_crossed=bool(args.crossed_output))
            if args.crossed_output:
                crossed.append({
                    "support": {"offset_metres": retained["support"]["offset_metres"]},
                    "crossed_dependence": result.pop("crossed_dependence"),
                })
            verified.append({"file": name, **result})
        if args.crossed_output:
            report = {
                "contrast": previous["contrast"],
                "input_hashes": receipt["inputs"],
                "model_code_sha256": receipt["model_sha256"],
                "grids": crossed,
            }
            with args.crossed_output.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
        print(json.dumps(verified, indent=2))
        return
    if args.measurements is None:
        parser.error("--measurements is required when preparing controlled designs")
    working = Path(__file__).with_name("Medieval_validation_specification.json")
    verified, data = prepare(args.source_root, working, args.measurements)
    if verified["inputs"] != previous["input_hashes"]:
        raise ValueError("At least one Swedish input checksum differs from the comparison reference")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "scope": "Local controlled verification. Row-level analytic matrices. No public redistribution.",
        "model_sha256": previous["model_code_sha256"],
        "inputs": verified["inputs"],
        "cases": [],
    }
    for retained in previous["grids"]:
        offset = retained["support"]["offset_metres"]
        path = args.output / f"medieval_grid_{offset}.npz"
        save_case(data, offset, path)
        result = verify_case(path, retained, LabelMixture)
        report["cases"].append({"file": path.name, "sha256": file_hash(path), **result})
    with (args.output / "verification.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report["cases"], indent=2))


if __name__ == "__main__":
    main()
