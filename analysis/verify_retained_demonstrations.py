"""Verifies the retained Swedish results that support the article and supplement."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sqlite3
from statistics import fmean

from threadpoolctl import threadpool_limits

from . import collect_demonstrations as display
from . import export_supporting_tables as tables
from . import extensions, public_mannaberg, results, supplementary


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_demonstrations(archive, public):
    retained = archive / "results"
    migration = retained / "chronology.sqlite"
    actual = display.demonstrations(archive, migration, public.parent)
    if actual != read_json(public / "article/Swedish_demonstrations.json"):
        raise ValueError("Retained archive does not reconstruct the packaged demonstrations")
    observed_common, _, _, _ = supplementary.complete_comparisons(retained)
    expected_common = supplementary.read_tsv(public / "supporting_data/common_period_comparisons.tsv")
    if observed_common != expected_common or len(expected_common) != 840:
        raise ValueError("Archived common-period estimates differ from the packaged table")
    allocations, _ = supplementary.allocation_values(retained)
    allocation_summaries, _ = supplementary.summarize_allocations(allocations)
    for name, observed in (
        ("common_period_allocation_fits.tsv", allocations),
        ("common_period_allocation_summary.tsv", allocation_summaries),
    ):
        expected = supplementary.read_tsv(public / "supporting_data" / name)
        observed = [{key: str(value) for key, value in row.items()} for row in observed]
        if observed != expected:
            raise ValueError(f"Archived allocation estimates differ from {name}")
    with (public / "supporting_data/paired_date_and_source_pool_fits.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        row_count = 0
        for entry, observed in zip(csv.DictReader(stream), tables.paired_rows(migration), strict=True):
            expected = (entry["record_pool"], entry["grid_offset_m"], entry["allocation"],
                        entry["contrast"], float(entry["conditional_mode"]),
                        float(entry["inverse_hessian_standard_error"]))
            pool, grid, draw, contrast, mode, error = observed
            observed = (pool, str(grid), str(draw), contrast, mode, error)
            if expected != observed:
                raise ValueError("Archived paired fit differs from its packaged table row")
            row_count += 1
        if row_count != 15_480:
            raise ValueError("Incomplete paired summary")
    return {
        "figure_and_regional_evidence": "verified", "common_period_comparisons": len(expected_common),
        "common_period_allocation_estimates": len(allocations),
        "common_period_allocation_summary_rows": len(allocation_summaries),
        "paired_fit_contrasts": row_count, "demonstration_input_hashes": actual["source_hashes"],
    }


def check_selection_and_benchmark(archive):
    screen = (archive / "historical_screen.sqlite").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(screen, uri=True) as db:
        axes, = db.execute("select count(*) from exploratory_axes").fetchone()
        fits, = db.execute("select count(*) from exploratory_fit_diagnostics").fetchone()
        contrasts, adjusted = db.execute(
            "select count(*),sum(holm_p=1) from exploratory_contrasts"
        ).fetchone()
    if (axes, fits, contrasts, adjusted) != (1664, 1352, 9984, 9984):
        raise ValueError("The historical screen differs from the full reported selection record")

    path = (archive / "benchmarks.sqlite").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(path, uri=True) as db:
        experiments = {}
        for scenario, method, status, details in db.execute(
            "select scenario,method,status,details from fits where family='chronology'"
        ):
            if status != "passed":
                raise ValueError("Unresolved fit in the specified temporal benchmark")
            experiments.setdefault(scenario, {}).setdefault(method, []).append(json.loads(details))
    if len(experiments) != 13 or sum(len(r) for m in experiments.values() for r in m.values()) != 17_400:
        raise ValueError("The temporal benchmark is incomplete")
    rates = {}
    for scenario, methods in experiments.items():
        full = methods["periods"]
        for comparator in ("geography", "pooled"):
            for metric, direction in (("expected_log", 1), ("expected_brier", -1)):
                difference = fmean(row[metric] for row in full) - fmean(
                    row[metric] for row in methods[comparator]
                )
                if direction * difference >= 0:
                    raise ValueError("The reported direction of predictive performance differs")
        if scenario.endswith("_0.4") or scenario == "recording_Migration":
            rates[scenario] = fmean(row["correct_nomination"] for row in full)
    injected = [v for key, v in rates.items() if key.endswith("_0.4")]
    if [min(injected), max(injected)] != [0.0575, 0.1475] or rates["recording_Migration"] != 0:
        raise ValueError("The temporal nomination rates differ from the article")
    return {
        "explored_axes": axes, "fitted_screen_designs": fits, "screened_contrasts": contrasts,
        "holm_adjusted_to_one": adjusted, "temporal_benchmark_fits": 17_400,
        "unique_period_nomination_rates": rates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help='Directory containing the controlled Swedish study inputs.')
    parser.add_argument("--collection", type=Path, required=True, help='Directory containing the retained numerical result collection.')
    parser.add_argument("--output", type=Path, required=True, help='Output path for the verification results.')
    args = parser.parse_args()
    archive = args.archive / "results"
    collection = args.collection
    public_results = Path(__file__).resolve().parent.parent / "results"
    with threadpool_limits(limits=1):
        summary = check_demonstrations(args.archive, public_results)
        selection = check_selection_and_benchmark(archive)
        designs = [collection / name / "designs.json" for name in ("inference", "appraisal", "branches")]
        posterior = [results.verify_posterior(archive / group, design)
                     for group, design in zip(results.GROUPS, designs, strict=True)]
        conditional = results.verify_conditionals(archive / "current/conditional.sqlite", designs[0])
        extended = extensions.verify(collection, archive)
        focused = results.verify_posterior(
            archive / "focused_medieval", collection / "focused_medieval/designs.json"
        )
        if {row["job"] for row in focused} != {
            f"medieval_{model}_{grid}" for model in ("profile", "joint") for grid in (0, 100000)
        }:
            raise ValueError("Expected four focused medieval posterior jobs")
    receipt = {
        "scope": "Verification of retained numerical results and their tables. No new fitting.",
        "demonstrations": summary,
        "selection_and_benchmark": selection,
        "original_posteriors": sum(len(group) for group in posterior),
        "original_conditionals": conditional,
        "extension_posteriors": len(extended["posterior"]),
        "focused_medieval_posteriors": len(focused),
        "total_posterior_jobs": sum(len(group) for group in posterior)
        + len(extended["posterior"]) + len(focused),
        "retained_posterior_rows": {
            "original_22_jobs": sum(row["draws"] for group in posterior for row in group),
            "extension_eight_jobs": sum(row["draws"] for row in extended["posterior"]),
            "focused_medieval_four_jobs": sum(row["draws"] for row in focused),
        },
        "representation_conditionals": extended["representation"],
        "shared_support_conditionals": extended["common_support"],
        "evaluation_method_records": extended["evaluation"]["method_records"],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
