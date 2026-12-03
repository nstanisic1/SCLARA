"""Checks the packaged evidence and reproduces the public SCLARA examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def verify_hashes(root):
    expected = root / "SHA256SUMS.txt"
    for line in expected.read_text(encoding="utf-8").splitlines():
        digest, separator, relative = line.partition("  ")
        path = root / relative
        if not separator or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid package path: {relative}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Retained file differs from its manifest: {relative}")


def command(*arguments):
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    subprocess.run([sys.executable, "-B", *map(str, arguments)], check=True, cwd=ROOT, env=env)


def verify_medieval_estimates(retained, reproduced):
    def read(name):
        return json.loads(name.read_text(encoding="utf-8"))

    expected, actual = read(retained), read(reproduced)
    for field in ("input_hashes", "model_code_sha256", "contrast"):
        if expected[field] != actual[field]:
            raise ValueError(f"The authorized inputs do not match {field}")
    for known, result in zip(expected["grids"], actual["grids"], strict=True):
        if known["support"]["focal_lineage_support"] != result["support"]["focal_lineage_support"]:
            raise ValueError("Reconstructed focal lineage counts differ from the retained comparison")
        for model, rows in known["fits"].items():
            for term, parameters in rows["contrasts"].items():
                fitted = result["fits"][model]["contrasts"][term]
                if not math.isclose(parameters["mode"], fitted["mode"], rel_tol=0, abs_tol=1e-5):
                    raise ValueError(f"Does not reproduce the retained {model} contrast for {term}")
        for model, prior in known["grouped_predictions"]["models"].items():
            fresh = result["grouped_predictions"]["models"][model]
            if not math.isclose(prior["mean_unit_log_loss"], fresh["mean_unit_log_loss"],
                                rel_tol=0, abs_tol=1e-5):
                raise ValueError(f"Does not reproduce the retained {model} log loss")
        pair = result["grouped_predictions"]["conditional_pair"]
        prior_pair = known["grouped_predictions"]["conditional_pair"]
        for field in ("positive_category", "negative_category", "units", "proxy_blocks"):
            if pair[field] != prior_pair[field]:
                raise ValueError(f"Conditional-pair prediction support differs for {field}")
        for model, scores in prior_pair["models"].items():
            for metric, value in scores.items():
                if not math.isclose(value, pair["models"][model][metric], rel_tol=0, abs_tol=1e-5):
                    raise ValueError(f"Conditional-pair {model} {metric} does not reproduce")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--restricted-source-root", type=Path)
    parser.add_argument("--retained-measurements", type=Path)
    parser.add_argument("--figure-font", default="Arial", help='Installed font family for figure labels.')
    args = parser.parse_args()
    if args.retained_measurements and not args.restricted_source_root:
        parser.error("Supply the restricted source root with the retained measurements")
    output = args.output.resolve()
    verify_hashes(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    command("-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py")
    command("-m", "examples.minimal", "--output", output / "Example")
    inputs = ROOT / "results" / "article"
    figures = [
        "-m", "analysis.review_figures",
        "--demonstrations", inputs / "Swedish_demonstrations.json",
        "--medieval-modes", inputs / "Medieval_comparison_modes.json",
        "--geographic-support", inputs / "Medieval_geographic_support.json",
        "--output", output / "Figures",
        "--font", args.figure_font,
    ]
    for option, file_name in (
        ("--posterior", "Medieval_posterior_summary.json"),
        ("--crossed", "Medieval_crossed_dependence.json"),
    ):
        path = inputs / file_name
        if path.is_file():
            figures.extend([option, path])
    command(*figures)
    command(
        "-m", "analysis.supplementary_figures",
        "--benchmarks", inputs / "Chronology_benchmarks.json",
        "--comparisons", ROOT / "results" / "supporting_data" / "common_period_comparisons.tsv",
        "--output", output / "Supplementary_figures",
        "--font", args.figure_font,
    )
    if args.restricted_source_root:
        source = args.restricted_source_root.resolve()
        measurement = [
            "-m", "analysis.check_medieval_measurements",
            "--source-root", source,
            "--output", output / "Medieval_measurement_verification.json",
        ]
        fit = [
            "-m", "analysis.fit_medieval_comparison",
            "--source-root", source,
            "--output", output / "Medieval_comparison_modes.json",
            "--grouped-predictions",
        ]
        overlap = [
            "-m", "analysis.audit_medieval_score_overlap",
            "--source-root", source,
            "--output", output / "Medieval_score_overlap.json",
        ]
        if args.retained_measurements:
            archive = args.retained_measurements.resolve()
            measurement.extend(["--measurements", archive])
            fit.extend(["--measurements", archive])
            overlap.extend(["--measurements", archive])
        command(*overlap)
        command(*measurement)
        command(*fit)
        verify_medieval_estimates(
            inputs / "Medieval_comparison_modes.json", output / "Medieval_comparison_modes.json"
        )


if __name__ == "__main__":
    main()
