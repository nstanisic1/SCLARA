"""Reproduces the common-period score at Mannaberg's archaeological representative point."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.landscapes import measure_landscapes
from analysis.measure import Calibration, read_json, source_pool


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


DEFINITION_VERSIONS = Path(__file__).resolve().parents[1] / "results/supporting_data/definition_versions.tsv"


def historical_input_hashes(inputs):
    """Resolves original definition identities from the supplied provenance table."""
    with DEFINITION_VERSIONS.open(encoding="utf-8", newline="") as stream:
        entries = list(csv.DictReader(stream, delimiter="\t"))
    definitions = {row["path"]: row for row in entries}
    if len(definitions) != len(entries):
        raise ValueError("Duplicate source-definition identity")
    result = dict(inputs)
    for field, path in (
        ("specification", "analysis/specification.json"),
        ("archaeological_coordinate_inventory", "results/supporting_data/archaeological_coordinates.tsv"),
    ):
        definition = definitions[path]
        original = definition["source_definition_sha256"]
        supplied = definition["software_definition_sha256"]
        for digest in (original, supplied):
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid source-definition checksum")
        if inputs[field] not in (original, supplied):
            raise ValueError("Unrecognized archaeological definition: " + path)
        result[field] = original
    return result


def build(archive, database, ledger, specification, coordinates):
    """Computes the specified archaeological measurement without genealogy records."""
    spec = read_json(specification)
    if sha256(archive) != spec["source_archives"]["archaeology.zip"]:
        raise ValueError("Unexpected archaeological source archive")
    with coordinates.open(encoding="utf-8-sig", newline="") as stream:
        matches = [
            row for row in csv.DictReader(stream, delimiter="\t")
            if row["entity_type"] == "archaeological_site" and row["entity_id"] == "L1996:7017"
        ]
    if len(matches) != 1:
        raise ValueError("The coordinate inventory must contain one Mannaberg site record")
    row = matches[0]
    lat, lon = float(row["latitude_decimal"]), float(row["longitude_decimal"])
    common = spec["common"]
    if sha256(ledger) != spec.get("source_adjudications_sha256"):
        raise ValueError("The archaeological adjudications differ from the specification")
    calibration = Calibration(archive)
    pool = source_pool(
        database, archive, common["rules"], common["pool_periods"], calibration, read_json(ledger)
    )
    if (len(pool["rows"]), len(pool["sites"])) != (14781, 3661):
        raise ValueError("Unexpected common-period archaeological pool")
    arrays, _ = measure_landscapes(
        pool, common["periods"], common["families"], calibration,
        common["rules"]["seed"], common["position_streams"],
        [{"lat": lat, "lon": lon}], common["basis"],
    )
    period_index = [p[0] for p in common["periods"]].index("Late_Neolithic")
    basis = common["basis"]
    proximity = arrays["proximity_draws"][:, 0, period_index, :].mean(axis=0)
    standardized = (proximity - proximity.mean() - np.asarray(basis["center"])) / basis["scale"]
    loading = np.asarray(basis["loadings"])[:, 2]
    contributions = standardized * loading / np.sqrt(basis["eigenvalues"][2])
    score = float(contributions.sum())
    np.testing.assert_allclose(score, arrays["scores"][0, period_index, 2], atol=1e-12, rtol=0)
    inputs = {
        "archaeology_archive": sha256(archive),
        "archaeological_database": sha256(database),
        "archaeological_adjudications": sha256(ledger),
        "specification": sha256(specification),
        "archaeological_coordinate_inventory": sha256(coordinates),
    }
    return {
        "site": "Mannaberg",
        "reported_site_key": "L1996:7017",
        "point_role": "public_archaeological_site_representative",
        "position": {"latitude": lat, "longitude": lon},
        "date_and_position_draws": 64,
        "reference_scaled_score": score,
        "features": [
            {
                "name": name, "loading": float(weight), "mean_proximity": float(prox),
                "contribution": float(term),
            }
            for name, weight, prox, term in zip(common["families"], loading, proximity, contributions, strict=True)
        ],
        "input_sha256": inputs,
        "historical_input_sha256": historical_input_hashes(inputs),
    }


def from_source_root(source_root, code_root):
    """Rebuilds the illustration from the archaeological inputs in the retained archive."""
    return build(
        source_root / "data/sources/archaeology.zip",
        source_root / "data/archaeology.sqlite",
        source_root / "data/adjudications.json",
        code_root / "analysis/specification.json",
        code_root / "results/supporting_data/archaeological_coordinates.tsv",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "database", "ledger", "specification", "coordinates", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = build(args.archive, args.database, args.ledger, args.specification, args.coordinates)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
