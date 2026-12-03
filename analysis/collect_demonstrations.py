"""Extracts traceable Swedish demonstration values without paternal-origin coordinates."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sqlite3

import numpy as np

from . import public_mannaberg

TEMPORAL_CONTRAST = "Late_Neolithic_minus_Roman_Iron_Age__PC3__I1_vs_R1a_Z284"
MIGRATION_CONTRAST = "Migration__I1_vs_R1a_Z284"
GEOGRAPHIC_MODELS = ("linear_0", "linear_100000", "quadratic_0", "quadratic_100000")


def hashed_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_estimate(row, key, with_interval):
    status, metadata, raw, expected = row
    if status != "passed" or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("A retained shared-coverage fit is incomplete or corrupted")
    index = json.loads(metadata)["contrast_names"].index(key)
    with np.load(io.BytesIO(raw), allow_pickle=False) as values:
        point = float(values["contrast_mean"][index])
        if not with_interval:
            return point
        error = float(values["contrast_sd"][index]) * 1.959963984540054
        return dict(mean=point, lower=point - error, upper=point + error)


def temporal_comparison(evidence, retained):
    rows = []
    with sqlite3.connect(retained.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for job in GEOGRAPHIC_MODELS:
            records = db.execute(
                "select family,status,details,arrays,sha256 from fits "
                "where job=? order by family, cast(replicate as integer)",
                (f"shared_support_{job}",),
            ).fetchall()
            conditional = [entry[1:] for entry in records if entry[0] == "conditional"]
            if len(conditional) != 1:
                raise ValueError(f"Incorrect number of coverage fits for {job}")
            weighted = [read_estimate(entry[1:], TEMPORAL_CONTRAST, False)
                        for entry in records if entry[0] == "crossed_dependence"]
            rows.append({
                "model": job,
                "all_units": evidence["posterior"][job][TEMPORAL_CONTRAST],
                "shared_coverage": read_estimate(conditional[0], TEMPORAL_CONTRAST, True),
                "reweighting_intervals": np.quantile(weighted, [0.025, 0.5, 0.975]).tolist()
                if weighted else None,
                "reweighting_count": len(weighted),
            })
    return rows


def migration_comparison(evidence, retained):
    rows = []
    with sqlite3.connect(retained.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for grid in ("0", "100000"):
            for pool in ("fixed_original_pool", "expanded_pool"):
                archived = evidence["paired"][pool][grid][MIGRATION_CONTRAST]
                raw, = db.execute(
                    "select details from paired_summary where scenario=? and origin=? and contrast=?",
                    (pool, grid, MIGRATION_CONTRAST),
                ).fetchone()
                original = json.loads(raw)
                np.testing.assert_allclose(original["mode_quantiles"], archived["mode_quantiles"],
                                           rtol=0, atol=1e-12)
                lower, median, upper = np.asarray(original["mode_quantiles"])[[1, 2, 3]].tolist()
                rows.append({
                    "grid": int(grid),
                    "pool": pool,
                    "material_date_allocations": int(original["n"]),
                    "strict_original_mode": float(original["strict_mode"]),
                    "allocation_median": median,
                    "allocation_range": [lower, upper],
                })
    return rows


def regional_comparison(retained):
    key = "Late_Neolithic__PC3__I1_vs_R1a_Z284"
    with sqlite3.connect(retained.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            "select job,replicate,status,details,arrays,sha256 from fits where family='region' "
            "order by job,replicate"
        ).fetchall()
    if len(rows) != 12:
        raise ValueError("Incorrect number of original regional comparisons")
    return [
        {
            "model": model,
            "region": region,
            "estimate": read_estimate(raw, key, True),
            "units": json.loads(raw[1])["units"],
        }
        for model, region, *raw in rows
    ]


def coverage_counts(evidence, path):
    source = json.loads(path.read_text(encoding="utf-8"))["categories"]
    return [
        {"lineage": label, "original_units": count,
         "shared_units": source[label]["units"], "shared_blocks": source[label]["blocks"]}
        for label, count in zip(evidence["categories"], evidence["cohort"]["category_counts"], strict=True)
    ]


def demonstrations(source_root, migration_database, code_root):
    """Reconstructs the article’s demonstration values from their retained source inputs."""
    original = source_root / "build" / "portable_figure_data" / "evidence.json"
    directory = source_root / "results"
    shared = directory / "common_support" / "conditional.sqlite"
    support = directory / "common_support" / "support.json"
    regional = directory / "current" / "conditional.sqlite"
    evidence = json.loads(original.read_text(encoding="utf-8"))
    return {
        "source_hashes": {
            "Seven-family posterior and chronology aggregates": hashed_file(original),
            "Shared-coverage fits": hashed_file(shared),
            "Shared-coverage counts": hashed_file(support),
            "Regional fits": hashed_file(regional),
            "Migration-period pairing archive": hashed_file(migration_database),
        },
        "Mannaberg": public_mannaberg.from_source_root(source_root, code_root),
        "Temporal comparison": temporal_comparison(evidence, shared),
        "Regional comparison": regional_comparison(regional),
        "Shared-coverage counts": coverage_counts(evidence, support),
        "Migration-period comparison": migration_comparison(evidence, migration_database),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--migration-database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = demonstrations(
        args.source_root, args.migration_database, Path(__file__).resolve().parents[1]
    )
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(results, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
