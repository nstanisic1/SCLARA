"""Writes the supplementary comparisons as plain, aggregate tables."""

from __future__ import annotations

import argparse
import csv
from contextlib import closing
import io
import json
from pathlib import Path
import shutil
import sqlite3

import numpy as np

from analysis.chronology import canonical_pool_name


def write_table(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def paired_rows(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        identities = set()
        for pool, draw, grid, status, detail, blob in db.execute(
            "select scenario,replicate,origin,status,details,arrays from paired_fit "
            "order by origin, scenario, replicate"
        ):
            pool = canonical_pool_name(pool)
            key = pool, draw, grid
            if key in identities:
                raise ValueError("Duplicate paired fit identity: " + str(key))
            identities.add(key)
            if status != "passed":
                raise ValueError(f"Incomplete original pairing for {pool}, {draw}, {grid}")
            names = json.loads(detail)["contrast_names"]
            with np.load(io.BytesIO(blob), allow_pickle=False) as result:
                values = result["contrast_mean"]
                sd = np.sqrt(np.diag(result["contrast_covariance"]))
                for term, value, error in zip(names, values, sd, strict=True):
                    yield pool, grid, draw, term, float(value), float(error)


def medieval_rows(work, posterior):
    fits = json.loads((work / "Medieval_comparison_modes.json").read_text(encoding="utf-8"))
    crossed = json.loads((work / "Medieval_crossed_dependence.json").read_text(encoding="utf-8"))
    for base, sensitivity in zip(fits["grids"], crossed["grids"], strict=True):
        grid = base["support"]["offset_metres"]
        if grid != sensitivity["support"]["offset_metres"]:
            raise ValueError("Grid changed between fits and sensitivity")
        for model, estimates in base["fits"].items():
            for term, data in estimates["contrasts"].items():
                yield grid, model, term, "conditional", data["mode"], *data["approximate_interval_95"], ""
                if model in sensitivity["crossed_dependence"]:
                    reweighted = sensitivity["crossed_dependence"][model]
                    lo, mid, hi = reweighted["terms"][term]["quantiles_025_50_975"]
                    yield grid, model, term, "crossed_reweighting", mid, lo, hi, reweighted["retained"]
                sampled = posterior.get(str(grid), {}).get(model, {}).get(term)
                if sampled:
                    yield grid, model, term, "conditional_posterior", sampled["mean"], sampled["lower"], (
                        sampled["upper"]
                    ), posterior["diagnostics"][f"medieval_{model}_{grid}"]["draws"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paired = parser.add_mutually_exclusive_group(required=True)
    paired.add_argument("--paired-database", type=Path)
    paired.add_argument("--paired-table", type=Path, help='Verified paired aggregate export used as input.')
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--posterior", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    output_paired = args.output / "paired_date_and_source_pool_fits.csv"
    if args.paired_table:
        shutil.copyfile(args.paired_table, output_paired)
    else:
        write_table(
            output_paired,
            ("record_pool", "grid_offset_m", "allocation", "contrast", "conditional_mode",
             "inverse_hessian_standard_error"),
            paired_rows(args.paired_database),
        )
    posterior = json.loads(args.posterior.read_text(encoding="utf-8")) if args.posterior else {}
    write_table(
        args.output / "medieval_estimates.csv",
        ("grid_offset_m", "model", "score", "summary", "point", "lower", "upper", "draws"),
        medieval_rows(args.comparison, posterior),
    )


if __name__ == "__main__":
    main()
