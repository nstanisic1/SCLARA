"""Verifies retained Stan draws and exports aggregate medieval comparisons."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def job_summary(folder, job, design, frozen):
    data = folder / f"{job}_draws.csv.gz"
    estimates = folder / f"{job}_contrasts.csv"
    result = read_json(folder / f"{job}.json")
    expected = (
        result["design_sha256"] == frozen["designs_sha256"]
        and result["model_sha256"] == frozen["stan_sha256"]
        and result["draws_sha256"] == sha(data)
        and result["contrasts_sha256"] == sha(estimates)
        and result["labels"] == len(design["y"])
        and result["localities"] == len(design["x"])
    )
    if not expected:
        raise ValueError(f"Source or result identity failure in {job}")
    with estimates.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    terms = list(design["contrasts"])
    if [row["target"] for row in rows] != terms:
        raise ValueError(f"Wrong contrast order in {job}")
    with gzip.open(data, mode="rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = [
            f"beta[{position},{category}]"
            for category in range(1, len(design["categories"]))
            for position in range(1, len(design["scales"]) + 1)
        ]
        if reader.fieldnames != ["chain", "iteration", *columns]:
            raise ValueError(f"Coefficient layout differs for {job}")
        projected = [[] for _ in columns]
        chains = []
        for row in reader:
            chains.append((int(row["chain"]), int(row["iteration"])))
            for group, key in zip(projected, columns, strict=True):
                group.append(float(row[key]))
    if len(chains) != result["draws"] or len(chains) % 4:
        raise ValueError(f"Incorrect draw count in {job}")
    iterations = len(chains) // 4
    if chains != [(chain, draw) for chain in range(1, 5) for draw in range(1, iterations + 1)]:
        raise ValueError(f"Incomplete or incorrectly ordered chains in {job}")
    covariate_draws = np.array(projected).T
    if not np.isfinite(covariate_draws).all():
        raise ValueError(f"Nonfinite coefficient draws in {job}")
    summaries = {}
    for row in rows:
        term = row["target"]
        theta = covariate_draws @ np.asarray(design["contrasts"][term])
        if not np.isfinite(theta).all():
            raise ValueError((job, term, "Nonfinite reconstructed contrasts"))
        for field in ("mean", "median", "sd", "lower", "upper", "probability_positive",
                      "rhat", "ess_bulk", "ess_tail", "mcse_mean"):
            if not np.isfinite(float(row[field])):
                raise ValueError((job, term, field, "Nonfinite summary"))
        expected_values = {
            "mean": float(theta.mean()),
            "median": float(np.median(theta)),
            "sd": float(theta.std(ddof=1)),
            "lower": float(np.quantile(theta, 0.025)),
            "upper": float(np.quantile(theta, 0.975)),
            "probability_positive": float((theta > 0).mean()),
        }
        np.testing.assert_allclose(
            list(expected_values.values()), [float(row[key]) for key in expected_values],
            rtol=0, atol=1e-10, equal_nan=False,
        )
        if result["diagnostics"]["passed"]:
            summaries[term] = {
                **expected_values,
                **{key: float(row[key]) for key in ("rhat", "ess_bulk", "ess_tail", "mcse_mean")},
            }
    return summaries, {
        "status": result["status"],
        "draws": result["draws"],
        "diagnostics": result["diagnostics"],
        "attempts": result["attempts"],
        "data_verified": True,
        "contrasts_reconstructed": terms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true",
                        help="Verify the completed subset of jobs.")
    args = parser.parse_args()
    designs = args.design / "designs.json"
    frozen = read_json(args.design / "design_freeze.json")
    if sha(designs) != frozen["designs_sha256"] or sha(args.design / "mixture.stan") != frozen["stan_sha256"]:
        raise ValueError("The sampler input checksums differ from the recorded design")
    summary = {"0": {}, "100000": {}, "diagnostics": {}}
    jobs = read_json(designs)["jobs"]
    for key, design in jobs.items():
        if args.partial and not (args.design / "results" / f"{key}.json").is_file():
            continue
        estimates, checks = job_summary(args.design / "results", key, design, frozen)
        _, model, grid = key.split("_")
        if estimates:
            summary[grid][model] = estimates
        summary["diagnostics"][key] = checks
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
