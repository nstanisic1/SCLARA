"""Exports eligible medieval archaeological positions and coarse cohort support."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from pyproj import Transformer

from analysis.audit_medieval_support import TARGETS
from analysis.check_medieval_measurements import geographic_support, prepare, read_json


GRID_SIZE = 200_000
MIN_UNITS = 10
MIN_BLOCKS = 5
BOUNDARY_HASH = "239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255"
EXEMPLARS = {"L1941:2293": ("Uppsala", "oven_unspecified"),
             "L1998:6741": ("Leksand", "tar_kiln")}


def public_cell_status(data, reference):
    counts = data["counts"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    centres = np.add.reduceat(data["xy"], starts, axis=0) / counts[:, None]
    grids = []
    for archived in reference["grids"]:
        expected = archived["support"]
        offset = expected["offset_metres"]
        support, keep = geographic_support(data, offset)
        if any(support[key] != expected[key]
               for key in ("units", "shared_cells", "focal_lineage_support")):
            raise ValueError("Coarse display and model support differ")
        cells = np.floor((centres - offset) / GRID_SIZE).astype(int)
        displayed = []
        for easting, northing in np.unique(cells, axis=0):
            inside = (cells[:, 0] == easting) & (cells[:, 1] == northing)
            enough = inside.sum() >= MIN_UNITS and len(np.unique(data["blocks"][inside])) >= MIN_BLOCKS
            if enough:
                displayed.append({
                    "x": int(easting * GRID_SIZE + offset),
                    "y": int(northing * GRID_SIZE + offset),
                    "shared": bool(keep[inside].any()),
                })
        if sum(row["shared"] for row in displayed) != support["shared_cells"]:
            raise ValueError("At least one model cell is too sparse for the complete map")
        grids.append({"offset_m": offset, "all_retained_units": support["units"], "cells": displayed})
    return grids


def swedish_outline(root, project):
    with zipfile.ZipFile(root / "data/sources/paternal.zip") as archive:
        source = archive.read("references/country_boundaries.geojson")
    if hashlib.sha256(source).hexdigest() != BOUNDARY_HASH:
        raise ValueError("The map outline differs from the documented Natural Earth snapshot")
    countries = json.loads(source)["features"]
    geometry = next(row["geometry"] for row in countries if row["properties"]["ISO_A3"] == "SWE")
    if geometry["type"] != "MultiPolygon":
        raise ValueError("Unexpected geometry for the Swedish boundary")
    rings = []
    for exterior, *holes in geometry["coordinates"]:
        lon, lat = np.asarray(exterior).T
        x, y = project.transform(lon, lat)
        rings.append(np.rint(np.column_stack((x, y))).astype(int).tolist())
    return rings


def archaeological_positions(root, measurements, specification, project, measure):
    source = measurements / "later_pool.json.gz"
    with gzip.open(source, mode="rt", encoding="utf-8") as stream:
        pool = json.load(stream)
    registry = measure.load_position_streams(root / "data", specification,
                                             root / "data/sources/archaeology.zip")
    radii = {(r["latitude"], r["longitude"]): r["radius_m"] for r in registry["positions"].values()}
    definitions = measure.feature_definitions(specification["later"])
    design = measure.construct(pool, definitions, radii, registry)
    rows = []
    for feature in TARGETS:
        column = definitions.index(("Medieval", feature))
        for index in design["features"][column]["tg"]:
            geom = design["geometry"][index]
            lat, lon = geom["latitude"], geom["longitude"]
            x, y = project.transform(lon, lat)
            rows.append({
                "feature": feature, "site": geom["site_id"], "position": geom["position_id"],
                "x": round(x), "y": round(y), "radius_m": radii[(lat, lon)],
            })
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return rows, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--site-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))
    from analysis import measure

    working = Path(__file__).with_name("Medieval_validation_specification.json")
    checked, data = prepare(args.source_root, working, args.measurements)
    reference = read_json(args.comparison)
    if checked["inputs"] != reference["input_hashes"]:
        raise ValueError("The map input checksums differ from the matched medieval comparison")
    site_audit = read_json(args.site_audit)
    project = Transformer.from_crs("EPSG:4326", "EPSG:3006", always_xy=True)
    spec = read_json(args.source_root / "analysis/specification.json")
    sites, digest = archaeological_positions(args.source_root, args.measurements, spec, project, measure)
    if digest != site_audit["inputs"]["later_source_pool"]:
        raise ValueError("The mapped archaeological pool differs from the source review")
    for item in site_audit["archaeological_support"]:
        feature = item["feature"]
        if {row["site"] for row in sites if row["feature"] == feature} != {
            row["site"] for row in item["site_target_shares"]
        }:
            raise ValueError(f"Mapped and audited site membership differ for {feature}")
    labels = []
    for key, (label, feature) in EXEMPLARS.items():
        exemplar = [row for row in sites if row["site"] == key and row["feature"] == feature]
        if len(exemplar) != 1:
            raise ValueError(f"Expected one mapped representative for {key}")
        labels.append({**exemplar[0], "label": label})
    result = {
        "inputs": {**checked["inputs"], "later_source_pool": digest,
                   "natural_earth_snapshot": BOUNDARY_HASH},
        "crs": "EPSG:3006",
        "grid_size_m": GRID_SIZE,
        "display_threshold": {"units": MIN_UNITS, "broader_blocks": MIN_BLOCKS},
        "grids": [grid for grid in public_cell_status(data, reference) if grid["offset_m"] == 0],
        "sites": sites,
        "exemplars": labels,
        "swedish_outline": swedish_outline(args.source_root, project),
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
