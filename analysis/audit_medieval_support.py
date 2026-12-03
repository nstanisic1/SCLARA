"""Reconstructs archaeological target support on the two medieval grids."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from analysis.check_medieval_measurements import geographic_support, prepare


NEAR = np.exp(-75 / 50)
TARGETS = ("oven_unspecified", "well", "posthole", "tar_kiln")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unit_coverage(data, offset, keep):
    counts = data["counts"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    xy = data["xy"]
    centres = np.add.reduceat(xy, starts, axis=0) / counts[:, None]
    cells = np.floor((centres - offset) / 200000).astype(int)
    locality_cells = np.floor((xy - offset) / 200000).astype(int)
    allowed = {tuple(row) for row in cells[keep]}
    outside = np.array([tuple(row) not in allowed for row in locality_cells])
    target = data["target"]
    both = (target[:, :3].max(axis=1) >= NEAR) & (target[:, 3] >= NEAR)
    local_supported = np.add.reduceat(both, starts) > 0
    spans = []
    for begin, count in zip(starts[keep], counts[keep], strict=True):
        origin = xy[begin:begin + count]
        maximum = np.linalg.norm(origin[:, None] - origin[None, :], axis=2).max()
        spans.append(maximum / 1000)
    spans = np.asarray(spans)
    focal = {}
    for label in data["focal_categories"]:
        included = keep & (data["categories"] == label)
        covered = included & local_supported
        focal[data["levels"][label]] = {
            "units": int(included.sum()),
            "units_with_both_poles": int(covered.sum()),
            "proxy_blocks_with_both_poles": int(len(np.unique(data["blocks"][covered]))),
        }
    return {
        "grid_offset_m": offset,
        "units_spanning_more_than_100km": int((spans > 100).sum()),
        "units_spanning_more_than_200km": int((spans > 200).sum()),
        "units_with_a_locality_outside_a_shared_cell": int(
            (keep & (np.add.reduceat(outside, starts) > 0)).sum()
        ),
        "locality_rows_outside_shared_cell": int((np.repeat(keep, counts) & outside).sum()),
        "focal_near_both_poles": focal,
    }


def target_support(archive, source, spec, data, members, measure):
    pool_path = archive / "later_pool.json.gz"
    with gzip.open(pool_path, "rt", encoding="utf-8") as stream:
        pool = json.load(stream)
    archaeology = source / "data" / "sources" / "archaeology.zip"
    registry = measure.load_position_streams(source / "data", spec, archaeology)
    radii = {
        (r["latitude"], r["longitude"]): r["radius_m"]
        for r in registry["positions"].values()
    }
    definitions = measure.feature_definitions(spec["later"])
    measurement = measure.construct(pool, definitions, radii, registry)
    geography = read_json(source / "data" / "paternal.json")["spatial_positions"]
    sites = measurement["geometry"]
    positions = np.array([[row["lat"], row["lon"]] for row in geography])[data["local"]]
    results = []
    for column, feature in enumerate(TARGETS):
        domain = definitions.index(("Medieval", feature))
        candidates = measurement["features"][domain]["tg"]
        site_ids = np.array([sites[idx]["site_id"] for idx in candidates])
        site_order, site_index = np.unique(site_ids, return_inverse=True)
        accumulated = np.zeros(len(positions))
        aggregate = [np.zeros(len(site_order)) for _ in members]
        for draw in measurement["draws"]:
            distance = measure.distance(positions, draw[candidates])
            nearest = np.argmin(distance, axis=1)
            value = np.exp(-distance[np.arange(len(distance)), nearest] / 50)
            accumulated += value / len(measurement["draws"])
            for i, eligible in enumerate(members):
                aggregate[i] += np.bincount(
                    site_index[nearest[eligible]], weights=value[eligible] * data["weights"][eligible],
                    minlength=len(site_order),
                )
        error = np.max(np.abs(accumulated - data["target"][:, column]))
        if error > 1e-10:
            raise ValueError(f"The declared {feature} target search fails reconstruction by {error:.4g}")
        rows = [{"site": str(site), "county": pool["sites"][site]["county"]}
                for site in site_order]
        for offset, values in zip((0, 100000), aggregate, strict=True):
            for row, fraction in zip(rows, values / values.sum(), strict=True):
                row[f"proximity_share_{offset}"] = float(fraction)
        results.append({
            "feature": feature,
            "maximum_reconstruction_difference": float(error),
            "site_target_shares": rows,
        })
    with pool_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return results, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))
    from analysis import measure

    working = Path(__file__).with_name("Medieval_validation_specification.json")
    verified, data = prepare(args.source_root, working, args.measurements)
    specification = read_json(args.source_root / "analysis" / "specification.json")
    grids = []
    members = []
    for offset in (0, 100000):
        _, keep = geographic_support(data, offset)
        grids.append(unit_coverage(data, offset, keep))
        members.append(np.repeat(keep, data["counts"]))
    sites, digest = target_support(args.measurements, args.source_root, specification, data, members, measure)
    result = {
        "inputs": {**verified["inputs"], "later_source_pool": digest},
        "interpretation": (
            'Site shares are proportions of weighted nearest-target exponential proximity across 64 archaeological location realizations under the two specified grid origins. These shares do not measure regression influence. The shared-cell and near-pole diagnostics have different criteria and retain complete paternal locality bundles.'
        ),
        "geometry": grids,
        "archaeological_support": sites,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
