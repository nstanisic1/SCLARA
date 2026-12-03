"""Exports supplementary figure evidence and common-period allocation tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from .supplementary import allocation_values, complete_comparisons, summarize_allocations, write_tsv


CONDITIONS = (
    ("null", "Null"),
    ("Pre2800_0.2", "Pre 0.2"),
    ("Late_Neolithic_0.2", "LN 0.2"),
    ("Early_Bronze_0.2", "EB 0.2"),
    ("Migration_0.2", "Mig 0.2"),
    ("Pre2800_0.4", "Pre 0.4"),
    ("Late_Neolithic_0.4", "LN 0.4"),
    ("Early_Bronze_0.4", "EB 0.4"),
    ("Migration_0.4", "Mig 0.4"),
    ("shared_equal", "Equal 0.2"),
    ("pooled", "Pooled 0.4"),
    ("recording_null", "Selective recording / null"),
    ("recording_Migration", "Selective recording / Mig"),
)
PERIOD_CONDITIONS = (
    ("Pre2800_0.4", "4000–2800 BCE"),
    ("Late_Neolithic_0.4", "Late Neolithic"),
    ("Early_Bronze_0.4", "Early Bronze Age"),
    ("Migration_0.4", "Migration period"),
    ("recording_Migration", "Selective recording"),
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def chronology_benchmarks(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        records = db.execute(
            "SELECT scenario,method,details FROM summaries WHERE family='chronology' "
            "AND method IN ('periods','paired')"
        ).fetchall()
    lookup = {(scenario, method): json.loads(raw) for scenario, method, raw in records}
    expected = {(condition, method) for condition, _ in CONDITIONS
                for method in ("periods", "paired")}
    if len(records) != len(expected) or set(lookup) != expected:
        raise ValueError("Incomplete chronology benchmark summaries")
    nomination = []
    for condition, label in PERIOD_CONDITIONS:
        result = lookup[condition, "periods"]
        correct, wrong = result["correct_nomination"], result["wrong_nomination"]
        if result["total"] != 400 or result["passed"] != 400 or result["failed"] != 0:
            raise ValueError("The chronology benchmark must retain all 400 datasets")
        if correct["n"] != 400 or wrong["n"] != 400:
            raise ValueError("Incorrect nomination denominator")
        nomination.append(dict(
            condition=condition, label=label, datasets=400,
            correct_count=correct["count"], wrong_count=wrong["count"],
            estimate=correct["estimate"], lower_95=correct["lower"],
            upper_95=correct["upper"],
        ))
    prediction = []
    for condition, label in CONDITIONS:
        expected_replicates = 1000 if condition == "null" else 400
        retained = lookup[condition, "periods"]
        if (retained["total"], retained["passed"], retained["failed"]) != (
            expected_replicates, expected_replicates, 0
        ):
            raise ValueError("Incorrect chronology simulation count")
        for reference in ("geography", "pooled"):
            result = lookup[condition, "paired"][reference]["expected_log"]
            if result["n"] != expected_replicates or result["mcse"] < 0 or not np.isfinite(
                [result["mean"], result["mcse"]]
            ).all():
                raise ValueError("Invalid paired predictive comparison")
            prediction.append(dict(
                condition=condition, label=label, reference_model=reference,
                datasets=result["n"], mean_difference=result["mean"],
                monte_carlo_se=result["mcse"],
            ))
    return dict(
        schema="SCLARA-chronology-benchmarks-1",
        scope=("Fixed historical simulation using the previously selected posthole–hearth "
               "score. These experiments assess that design, rather than independently "
               "validating the seven-family archaeological measurements or "
               "historical lineage continuity."),
        source_sha256={"benchmarks.sqlite": sha256(database)},
        period_identification=nomination, predictive_comparison=prediction,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparisons, _, _, sources = complete_comparisons(args.results)
    allocations, allocation_sources = allocation_values(args.results)
    allocation_summary, _ = summarize_allocations(allocations)
    benchmark = chronology_benchmarks(args.results / "benchmarks.sqlite")
    args.output.mkdir(parents=True, exist_ok=False)
    write_tsv(args.output / "common_period_comparisons.tsv", comparisons)
    write_tsv(args.output / "common_period_allocation_fits.tsv", allocations)
    write_tsv(args.output / "common_period_allocation_summary.tsv", allocation_summary)
    (args.output / "Chronology_benchmarks.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest = dict(
        inputs={**sources, **allocation_sources, **benchmark["source_sha256"]},
        posterior_estimates=len(comparisons), allocation_estimates=len(allocations),
        allocation_summary_rows=len(allocation_summary), period_identification_points=5,
        paired_prediction_points=26,
        files={p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()},
    )
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("inputs", "files")}))


if __name__ == "__main__":
    main()
