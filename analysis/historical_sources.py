"""Source-resolved inputs for the historical four-window comparison.

The original source frame and per-assay random quantiles remain fixed. Verified
record, eligibility, site and geometry decisions precede empirical measurement.
The original simulation experiment retains its separate generating fixture.
"""
from pathlib import Path
import collections
import copy
import gzip
import hashlib
import json
import re

import numpy as np

from analysis import chronology
from analysis.measure import Calibration, read_adjudications, source_pool

SCHEMA = "sclara-empirical-chronology-1"


def source_rules(data, specification):
    decisions = json.loads(chronology.source_member(data, "comparison_decisions.json"))
    older = decisions["older_rules"]
    quality = decisions["function_and_quality_rules"]["decisions"]
    exclusions = {}
    for aid in sorted(set(older) | set(quality)):
        patch = {**older.get(aid, {}), **quality.get(aid, {})}
        if patch.get("eligible") is False or patch.get("comparison_eligible") is False:
            exclusions[aid] = patch.get("reason", "Historical eligibility exclusion")
    for aid in ("C14:14586", "C14:14587"):
        exclusions[aid] = "Unresolved original laboratory measurement conflict"
    exclusions.update(specification["common"]["rules"]["exclusions"])
    return dict(families={}, exclusions=exclusions,
                feature_updates=copy.deepcopy(specification["common"]["rules"]["feature_updates"]))


def historical_key(row):
    lab = re.sub("[^a-z0-9]", "", str(row["lab_id"]).casefold())
    if lab in ("", "none", "null", "na"):
        lab = "fallback:" + row["evidence_group"] + ":" + str(float(row["age"])) + ":" + str(float(row["error"]))
    return "lab:" + lab


def connected_groups(rows, sites):
    parent = {r["evidence_group"]: r["evidence_group"] for r in rows}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    labs = collections.defaultdict(list)
    for row in rows:
        labs[row["calibration_key"]].append(row["evidence_group"])
    for group in labs.values():
        for key in group[1:]:
            a, b = sorted((find(group[0]), find(key)))
            parent[b] = a
    for row in rows:
        row["retention_group"] = find(row["evidence_group"])
    groups = sorted({r["retention_group"] for r in rows})
    north = []
    for group in groups:
        ids = {r["site_id"] for r in rows if r["retention_group"] == group}
        north.append(np.mean([sites[s]["northing"] for s in sorted(ids)]))
    north = np.asarray(north)
    if not len(groups) or not np.isfinite(north).all() or north.std() <= 0:
        raise ValueError("Evidence groups require finite, varying northings")
    return groups, dict(zip(groups, (north - north.mean()) / north.std()))


def material_pool(data, specification):
    """Applies the shared source resolver before the historical period rules."""
    ledger = read_adjudications(data, specification)
    legacy = specification["posthole_hearth"]
    periods = [(name, *bounds) for name, bounds in
               zip(legacy["periods"], legacy["period_bounds"], strict=True)]
    calibration = Calibration(data / "sources/archaeology.zip")
    canonical = source_pool(data / "archaeology.sqlite", data / "sources/archaeology.zip",
                            source_rules(data, specification), periods, calibration, ledger)
    rows = copy.deepcopy(canonical["rows"])
    cal = {}
    windows = np.asarray(legacy["period_bounds"])
    for row in rows:
        key = historical_key(row)
        row["calibration_key"] = key
        age, error = float(row["age"]), float(row["error"])
        if key not in cal:
            years, probability = calibration.distribution(age, error)
            order = np.argsort(probability)[::-1]
            selected = order[:np.searchsorted(np.cumsum(probability[order]), .954) + 1]
            lo, hi = int(years[selected].min()), int(years[selected].max())
            pm = np.array([probability[(years >= start) & (years < end)].sum()
                           for start, end in windows])
            cal[key] = dict(years=years, probability=probability, envelope=[lo, hi],
                            period_probability=pm, age=age, error=error)
        elif (age, error) != (cal[key]["age"], cal[key]["error"]):
            raise ValueError("Conflicting historical laboratory parameters: " + key)
        lo, hi = cal[key]["envelope"]
        intersects = np.any((lo < windows[:, 1]) & (hi >= windows[:, 0]))
        row["latent_period"] = int(np.argmax(cal[key]["period_probability"])) if intersects else -1
    groups, northing = connected_groups(rows, canonical["sites"])
    pool = dict(rows=rows, calibration=cal, sites=canonical["sites"],
                geometry=canonical["geometry"], retention_groups=groups, northing=northing)
    report = dict(rows=len(rows), sites=len(pool["sites"]), geometries=len(pool["geometry"]),
                  calibrations=len(cal), retention_groups=len(groups),
                  exclusions=canonical["exclusions"], conflicts=canonical["conflicts"],
                  measurement="Only postholes and hearths are focal; other eligible contexts supply recording opportunity.",
                  interpretation="Dates concern reported material-context associations, not necessarily construction or occupation.")
    return pool, report


def reference_quantiles(original_keys, keys, replicates=64):
    """Preserves old assay quantiles when sources are added, withheld or regrouped."""
    if original_keys != sorted(set(original_keys)) or keys != sorted(set(keys)):
        raise ValueError("Laboratory keys must be distinct and sorted")
    original = np.array([np.random.default_rng(np.random.SeedSequence([2026110620, r])).random(len(original_keys))
                         for r in range(replicates)])
    index = {key: i for i, key in enumerate(original_keys)}
    result = np.empty((replicates, len(keys)))
    for j, key in enumerate(keys):
        if key in index:
            result[:, j] = original[:, index[key]]
        else:
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
            for r in range(replicates):
                result[r, j] = np.random.default_rng(np.random.SeedSequence([2026110620, r, seed])).random()
    return result


def original_frame(data, specification):
    """Recovers the original assertion and focal-feature frame without recoding it."""
    rules = json.loads(chronology.source_member(data, "comparison_decisions.json"))
    original, periods = {}, {}
    with chronology.read_database(data / "archaeology.sqlite") as db:
        repairs = {r[0]: json.loads(r[1]) for r in db.execute("select * from comparison_date_corrections")}
        site_map = dict(db.execute("select distinct original_site_id,corrected_site_id from source_site_corrections"))
        for period, (start, end) in zip(specification["periods"], specification["period_bounds"], strict=True):
            kept = []
            for rr in db.execute("select * from assertions where disposition='eligible_reported_context' and start_year>=? and end_year<?",
                                 (start, end)):
                row = dict(rr)
                aid = row["assertion_id"]
                if period == "Pre2800" and rules["older_rules"].get(aid, {}).get("eligible") is False:
                    continue
                if period == "Early_Bronze" and aid in ("C14:14586", "C14:14587"):
                    continue
                if aid in repairs:
                    lo, hi = repairs[aid]["calendar_envelope"]
                    if not (lo >= start and hi < end):
                        continue
                if aid in original:
                    raise ValueError("Original assertion belongs to multiple windows: " + aid)
                row["site_id"] = site_map.get(row["site_id"], row["site_id"])
                original[aid], periods[aid] = row, period
                kept.append(row)
            expected = {r[0] for r in db.execute("select site_id from comparison_recording_sites where period_id=?", (period,))}
            if {r["site_id"] for r in kept} != expected:
                raise ValueError("Original recording frame differs: " + period)
        focal = {r[0] for r in db.execute("select assertion_id from comparison_assertions where eligible=1")}
    if not focal.issubset(original):
        raise ValueError("Original focal records lie outside the original source frame")
    return original, periods, focal


def membership_sets(data, specification, pool, baseline):
    """Pairs source expansion with unchanged original per-assay date quantiles."""
    legacy = specification["posthole_hearth"]
    windows = [(p, *b) for p, b in zip(legacy["periods"], legacy["period_bounds"], strict=True)]
    original, original_period, focal = original_frame(data, legacy)
    old = {r["assertion_id"]: r for r in baseline["rows"]}
    new = {r["assertion_id"]: r for r in pool["rows"]}
    ledger = read_adjudications(data, specification)
    held = {r["assertion_id"] for r in ledger["eligibility_adjudications"]
            if r["action"] in ("hold", "retain_hold")}
    if set(original) - set(old) != {"C14:22950"}:
        raise ValueError("Original recording-only restoration differs")
    if set(original) - set(new) != {"C14:22950"} | (set(original) & held):
        raise ValueError("Unexplained loss from the original source frame")
    for aid in sorted(set(original) & set(new)):
        if (old[aid]["age"], old[aid]["error"]) != (new[aid]["age"], new[aid]["error"]):
            raise ValueError("Original containment requires explicit phase review: " + aid)
    special = original["C14:22950"]
    raw = json.loads(special["source_row_json"])
    extra = dict(assertion_id="C14:22950", site_id=special["site_id"], lab_id=special["lab_id"],
                 feature_id=None, age=float(raw["c14_age_bp"]), error=float(raw["c14_error"]),
                 calibration_key="lab:" + re.sub("[^a-z0-9]", "", special["lab_id"].lower()),
                 scope="Recording opportunity only; a reviewed hearth-pit is excluded from generic hearth exposure.")
    if extra["calibration_key"] in pool["calibration"] or extra["assertion_id"] in held:
        raise ValueError("Recording-only restoration conflicts with the source-reviewed evidence")
    if extra["site_id"] not in pool["sites"]:
        with chronology.read_database(data / "archaeology.sqlite") as db:
            row = db.execute("select * from sites where site_id=?", (extra["site_id"],)).fetchone()
        if row is None:
            raise ValueError("Recording-only site is absent from the source registry")
        pool["sites"][extra["site_id"]] = dict(row)
    parameters = dict(pool["calibration"])
    parameters[extra["calibration_key"]] = dict(age=extra["age"], error=extra["error"])
    cal = chronology.expand_material_pool(dict(calibration=parameters), data)["calibration"]
    keys = sorted(pool["calibration"])
    quantiles = reference_quantiles(sorted(baseline["calibration"]), keys)
    assignment = {}
    for j, key in enumerate(keys):
        c = cal[key]
        assignment[key] = c["years"][np.searchsorted(np.cumsum(c["probability"]), quantiles[:, j])]
    special_quantiles = np.array([np.random.default_rng(np.random.SeedSequence([2026110620, r, 22950])).random()
                                  for r in range(64)])
    c = cal[extra["calibration_key"]]
    assignment[extra["calibration_key"]] = c["years"][np.searchsorted(np.cumsum(c["probability"]), special_quantiles)]
    expanded = pool["rows"] + [extra]
    fixed = [row for row in expanded if row["assertion_id"] in original]
    selected = {(p, f): set() for p, _, _ in windows for f in ("posthole", "hearth", "recording")}
    for row in fixed:
        p = original_period[row["assertion_id"]]
        selected[p, "recording"].add(row["site_id"])
        if row["assertion_id"] in focal and row["feature_id"] in ("posthole", "hearth"):
            selected[p, row["feature_id"]].add(row["site_id"])
    sets = {("strict_date_containment", -1, p, f): ids for (p, f), ids in selected.items()}
    summaries = collections.defaultdict(list)
    for replicate in range(64):
        for scenario, rows in (("fixed_original_pool", fixed), ("expanded_pool", expanded),
                               ("eligible_context_pool", pool["rows"])):
            selected = {(p, f): set() for p, _, _ in windows for f in ("posthole", "hearth", "recording")}
            for row in rows:
                year = int(assignment[row["calibration_key"]][replicate])
                for period, start, end in windows:
                    if not start <= year < end:
                        continue
                    selected[period, "recording"].add(row["site_id"])
                    if row["feature_id"] in ("posthole", "hearth") and (scenario != "fixed_original_pool" or row["assertion_id"] in focal):
                        selected[period, row["feature_id"]].add(row["site_id"])
            for (period, feature), ids in selected.items():
                sets[scenario, replicate, period, feature] = ids
                summaries[scenario, period, feature].append(len(ids))
    report = dict(original_assertions=len(original), retained_original_assertions=len(fixed),
                  expanded_assertions=len(expanded), recording_only_restore=extra, seed=2026110620,
                  replicates=64, withheld_original_ids=sorted(set(original) & held),
                  original_focal_assertions=len(focal),
                  containment_rule="Original date-containment frame with corrected retained sites and feature classifications; changed original age/error requires separate phase review.",
                  quantile_rule="Original sequential quantiles remain unchanged; added keys use stable key-specific streams and the original recording-only assay retains its separate stream.",
                  summaries=[dict(scenario=s, period=p, feature=f, minimum=min(v),
                                  median=float(np.median(v)), maximum=max(v))
                             for (s, p, f), v in summaries.items()])
    return sets, report


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(data, measurements, specification_path, output):
    """Prepares the corrected empirical comparison independently of the benchmark."""
    current = chronology.read(specification_path)
    for name, expected in current["source_archives"].items():
        if digest(data / "sources" / name) != expected:
            raise ValueError("Source archive differs: " + name)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory for empirical chronology")
    baseline_report, baseline = chronology.material_pool(data, current["posthole_hearth"])
    pool, report = material_pool(data, current)
    memberships, membership_report = membership_sets(data, current, pool, baseline)
    strict = chronology.paired_source(memberships, "strict_date_containment", -1,
                                      current["posthole_hearth"]["periods"], pool["sites"])
    positions = chronology.read(data / "paternal.json")["spatial_positions"]
    output.mkdir(parents=True, exist_ok=True)
    spatial, metadata = chronology.make_spatial(pool, current["posthole_hearth"], current, positions, strict, output)
    del spatial
    (output / "material_pool.json.gz").write_bytes(gzip.compress(chronology.encode(chronology.compact_material_pool(pool)).encode(), mtime=0))
    rows = [dict(scenario=s, replicate=r, period=p, feature=f, sites=sorted(ids))
            for (s, r, p, f), ids in sorted(memberships.items())]
    (output / "memberships.json.gz").write_bytes(gzip.compress(chronology.encode(rows).encode(), mtime=0))
    report.update(reference_inventory=baseline_report, memberships=membership_report,
                  spatial_metadata=metadata, benchmark_design_used=False)
    (output / "material_report.json").write_text(chronology.encode(report) + "\n", encoding="utf-8")
    inputs = [data / "archaeology.sqlite", data / "paternal.json", data / "adjudications.json",
              data / "sources/archaeology.zip", measurements / "common_cohort.npz", specification_path]
    inputs += sorted(Path(__file__).parent.glob("*.py"))
    preparation = dict(schema=SCHEMA, source_files={str(p.resolve()): digest(p) for p in inputs},
                       artifacts={name: digest(output / name) for name in
                                  ("material_pool.json.gz", "memberships.json.gz", "material_report.json",
                                   "spatial.json", "material_proximity.npy")},
                       source_membership=membership_report,
                       original_benchmark_unchanged=True, contains_empirical_fit_results=False)
    (output / "preparation.json").write_text(chronology.encode(preparation) + "\n", encoding="utf-8")
    print("Prepared source-resolved empirical chronology", len(pool["rows"]), "assertions", flush=True)


def load_prepared(output):
    """Verifies the recorded source and prepared-file identities before fitting."""
    preparation = chronology.read(output / "preparation.json")
    if preparation.get("schema") != SCHEMA:
        raise ValueError("Empirical chronology requires prepare-empirical; original benchmark inputs are separate")
    for path, expected in preparation["source_files"].items():
        if digest(path) != expected:
            raise ValueError("Empirical source or implementation changed: " + path)
    for name, expected in preparation["artifacts"].items():
        if digest(output / name) != expected:
            raise ValueError("Empirical preparation artifact changed: " + name)
    rows = json.loads(gzip.decompress((output / "memberships.json.gz").read_bytes()))
    sets = chronology.canonical_memberships(
        ((r["scenario"], r["replicate"], r["period"], r["feature"]), set(r["sites"]))
        for r in rows
    )
    return sets, preparation["source_membership"]

def source_position_draws(geometry, sites, current):
    """Uses the same inherited and added-site streams in every historical comparison."""
    allowed = set(current["posthole_hearth"]["archaeological_position_stream_ids"])
    streams = {k: v for k, v in current["common"]["position_streams"].items() if k in allowed}
    if set(streams) != allowed:
        raise ValueError("An inherited archaeological position stream is missing")
    groups = collections.defaultdict(list)
    for row in geometry:
        groups[row["latitude"], row["longitude"]].append(row)
    draws, new = {}, []
    for coordinates, rows in groups.items():
        inherited = [streams[row["position_id"]] for row in rows if row["position_id"] in streams]
        if inherited:
            chosen = inherited[0]
            if not all(value == chosen for value in inherited):
                raise ValueError("Inconsistent streams at a shared coordinate")
            latitude, longitude, radius, seed = chosen
            if max(abs(coordinates[0] - latitude), abs(coordinates[1] - longitude)) >= 1e-9:
                raise ValueError("Inherited source coordinate differs")
            if max(sites[row["site_id"]]["source_uncertainty_m"] or 0 for row in rows) != radius:
                raise ValueError("Inherited source positional radius differs")
        else:
            latitude, longitude = coordinates
            radius = max(sites[row["site_id"]]["source_uncertainty_m"] or 0 for row in rows)
            seed = "SCLARA-MATERIAL-1:" + ",".join(sorted(row["position_id"] for row in rows))
            new.append(dict(position_ids=sorted(row["position_id"] for row in rows),
                            latitude=latitude, longitude=longitude, radius_m=radius, seed=seed))
        values = chronology.position_draws(latitude, longitude, radius, seed, 64)
        for row in rows:
            draws[row["position_id"]] = values
    return draws, new


def containment_panel(data, current):
    """Resolves sources and preserves the original date-containment definitions."""
    _, baseline = chronology.material_pool(data, current["posthole_hearth"])
    pool, source_report = material_pool(data, current)
    memberships, membership_report = membership_sets(data, current, pool, baseline)
    strict = chronology.paired_source(memberships, "strict_date_containment", -1,
                                      current["posthole_hearth"]["periods"], pool["sites"])
    original, periods, focal = original_frame(data, current["posthole_hearth"])
    return pool, strict, dict(source=source_report, memberships=membership_report,
                              original=original, periods=periods, focal=focal)
