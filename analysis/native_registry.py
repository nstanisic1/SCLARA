"""Normalizes retained native registry geometry beyond the original dated subset."""

from pathlib import Path
import hashlib
import json
import math
import struct

from pyproj import Transformer
from shapely import wkb


def read_extension(path, expected_sha256, archive_sha256):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("Native registry extension checksum differs")
    data = json.loads(raw)
    if (data.get("schema") != "sclara-native-registry-extension-1"
            or data.get("archaeological_source_archive_sha256") != archive_sha256):
        raise ValueError("Native registry extension belongs to a different source inventory")
    snapshot = data.get("national_snapshot_sha256", "")
    if len(snapshot) != 64 or any(c not in "0123456789abcdef" for c in snapshot):
        raise ValueError("Native registry extension has no valid snapshot checksum")
    return data, digest


def native_geometry(record):
    """Validates the retained GeoPackage blob before reading its geometry."""
    raw = bytes.fromhex(record["geopackage_blob_hex"])
    if hashlib.sha256(raw).hexdigest() != record["blob_sha256"]:
        raise ValueError("Native geometry checksum differs")
    if len(raw) < 9 or raw[:3] != b"GP\x00":
        raise ValueError("Unsupported GeoPackage header")
    flags = raw[3]
    if flags & 0xE0:
        raise ValueError("Unsupported GeoPackage geometry flags")
    endian = "<" if flags & 1 else ">"
    if struct.unpack(endian + "i", raw[4:8])[0] != 3006:
        raise ValueError("Native registry geometry is not in EPSG:3006")
    envelope = (flags >> 1) & 7
    size = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(envelope)
    if size is None:
        raise ValueError("Unsupported GeoPackage envelope")
    geometry = wkb.loads(raw[8 + size:])
    if geometry.is_empty or not all(math.isfinite(x) for x in geometry.bounds):
        raise ValueError("Native registry geometry is empty or nonfinite")
    return geometry


def add_registry_extension(database, path, expected_sha256, archive_sha256):
    """Adds verified native sites without overwriting the original source subset."""
    data, digest = read_extension(path, expected_sha256, archive_sha256)
    records = data["records"]
    ids = [r["registry"]["lamningsnummer"] for r in records]
    uuids = [r["registry"]["uuid"] for r in records]
    if not records or len(set(ids)) != len(ids) or len(set(uuids)) != len(uuids):
        raise ValueError("Native registry extension has empty or repeated site identities")
    transform = Transformer.from_crs(3006, 4326, always_xy=True)
    prepared = []
    for record in records:
        source = record["registry"]
        sid, uid = source["lamningsnummer"], source["uuid"]
        if database.execute("select 1 from sites where site_id=? or uuid=?", (sid, uid)).fetchone():
            raise ValueError("Native registry extension would overwrite an existing site: " + sid)
        geometries = record["geometries"]
        if not geometries:
            raise ValueError("Native registry site has no geometry: " + sid)
        positions, centres, local_ids = [], [], set()
        for row in geometries:
            table = row["table"]
            if table not in ("point", "linestring", "polygon") or row["lamning_uuid"] != uid:
                raise ValueError("Native geometry identity differs")
            pid = table + ":" + str(row["fid"])
            if pid in local_ids or database.execute("select 1 from positions where position_id=?", (pid,)).fetchone():
                raise ValueError("Native geometry identity already exists: " + pid)
            local_ids.add(pid)
            geometry = native_geometry(row)
            point = geometry.centroid
            x, y = point.x, point.y
            lon, lat = transform.transform(x, y)
            if not (9 <= lon <= 25 and 54 <= lat <= 70):
                raise ValueError("Native geometry lies outside broad Swedish coordinate bounds")
            bounds = geometry.bounds
            radius = max(math.hypot(xx - x, yy - y)
                         for xx in (bounds[0], bounds[2]) for yy in (bounds[1], bounds[3]))
            positions.append((pid, sid, lon, lat, x, y, radius, 1 / len(geometries), table, row["fid"]))
            centres.append((x, y, radius))
        uncertainty = []
        for row in record["uncertainty"]:
            if row["lamning_uuid"] != uid or row["lamningsnummer"] != sid:
                raise ValueError("Native positional-uncertainty identity differs")
            value = row["lagesosakerhet_i_meter"]
            if value is not None:
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid native positional uncertainty")
                uncertainty.append(value)
        x = sum(p[0] for p in centres) / len(centres)
        y = sum(p[1] for p in centres) / len(centres)
        lon, lat = transform.transform(x, y)
        radius = max(math.hypot(p[0] - x, p[1] - y) + p[2] for p in centres)
        uncertainty = max(uncertainty) if uncertainty else None
        site = (sid, uid, source["raa_nummer"], source["lamningstyp"], source["lamningsnamn"],
                source["lan"], source["kommun"], source["socken"], source["aktualitetstatus"],
                source["undersokningsstatus"], lon, lat, x, y, radius, uncertainty, f"{x:.3f},{y:.3f}")
        prepared.append((site, positions))
    # Complete extension validation precedes modification of source tables.
    all_position_ids = [p[0] for _, positions in prepared for p in positions]
    if len(all_position_ids) != len(set(all_position_ids)):
        raise ValueError("Native registry extension repeats a geometry across sites")
    for site, positions in prepared:
        database.execute("insert into sites values(" + ",".join("?" for _ in site) + ")", site)
        database.executemany("insert into positions values(?,?,?,?,?,?,?,?,?,?)", positions)

        def dms(value, positive, negative):
            seconds = abs(value) * 3600
            degrees = int(seconds // 3600)
            minutes = int((seconds - degrees * 3600) // 60)
            sec = seconds - degrees * 3600 - minutes * 60
            return f"{degrees} deg {minutes:02d} min {sec:04.1f} sec {positive if value >= 0 else negative}"

        database.execute("insert into site_coordinates values(?,?,?,?,?,?,?)",
                         (site[0], dms(site[11], "N", "S"), dms(site[10], "E", "W"),
                          "Published register geometry representative point, not an excavated sample position",
                          f"Kulturmiljöregistret national snapshot retained {data['snapshot_retained_date']}", site[15], site[14]))
    metadata = dict(extension_sha256=digest, national_snapshot_sha256=data["national_snapshot_sha256"],
                    snapshot_retained_date=data["snapshot_retained_date"], added_sites=ids,
                    added_positions=all_position_ids, original_assertions_and_panel_memberships_unchanged=True)
    database.execute("insert into metadata values(?,?)",
                     ("native_registry_extension", json.dumps(metadata, ensure_ascii=False)))
    return metadata
