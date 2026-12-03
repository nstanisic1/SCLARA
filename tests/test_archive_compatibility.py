"""Tests the identity checks for retained archaeological classifications and record pools."""

import csv
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis import chronology, materials, public_mannaberg
from analysis.export_supporting_tables import paired_rows


class MaterialArchiveTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("create table metadata(key text primary key,value text)")
        self.db.execute("create table assertions(assertion_id text primary key,material text,"
                        "species text,short_lived integer,dating_risk text,reasons text,disposition text)")
        self.db.execute("insert into assertions values(?,?,?,?,?,?,?)", (
            "A1", "hasselnötsskal", "", 0, "reservoir_or_material_review_needed",
            '["material_reservoir_not_resolved"]', "withheld"))
        self.metadata = materials.prepare_material_assertions(self.db)

    def metadata_update(self, **changes):
        self.metadata.update(changes)
        self.db.execute("update metadata set value=? where key='material_classification'",
                        (json.dumps(self.metadata),))

    def test_current_classification(self):
        self.assertEqual(materials.material_assertion_table(self.db), "material_assertions")

    def test_retained_implementation_and_decision_names(self):
        self.metadata_update(implementation_sha256=
            "975ed03093de831a0407c8264fbea501a812b1040c50bfc2ee2a64803dcc690e")
        decision = json.loads(self.db.execute("select decision_json from material_decisions").fetchone()[0])
        retained = dict(original=decision["source_classification"], current=decision["reclassified"])
        self.db.execute("update material_decisions set decision_json=?", (json.dumps(retained),))
        self.assertEqual(materials.material_assertion_table(self.db), "material_assertions")

    def test_unknown_implementation(self):
        self.metadata_update(implementation_sha256="0" * 64)
        with self.assertRaises(ValueError):
            materials.material_assertion_table(self.db)

    def test_changed_classification(self):
        self.db.execute("update material_assertions set short_lived=0")
        with self.assertRaises(ValueError):
            materials.material_assertion_table(self.db)

    def test_missing_assertion(self):
        self.db.execute("delete from material_assertions")
        with self.assertRaises(ValueError):
            materials.material_assertion_table(self.db)

    def test_changed_source_material(self):
        self.db.execute("update material_assertions set species='different taxon'")
        with self.assertRaises(ValueError):
            materials.material_assertion_table(self.db)

    def test_missing_decision(self):
        self.db.execute("delete from material_decisions")
        with self.assertRaises(ValueError):
            materials.material_assertion_table(self.db)

    def test_changed_decision_count(self):
        self.metadata_update(changed_assertions=0)
        with self.assertRaises(ValueError):
            materials.material_assertion_table(self.db)


class PoolIdentityTests(unittest.TestCase):
    def test_documented_pool_names(self):
        self.assertEqual(chronology.canonical_pool_name("frozen_containment"), "strict_date_containment")
        self.assertEqual(chronology.canonical_pool_name("package_A_pool"), "eligible_context_pool")
        self.assertEqual(chronology.canonical_pool_name("expanded_pool"), "expanded_pool")

    def test_unknown_pool(self):
        with self.assertRaises(ValueError):
            chronology.canonical_pool_name("other")

    def test_memberships(self):
        retained = {("frozen_containment", -1, "Migration", f): {i}
                    for i, f in enumerate(("posthole", "hearth", "recording"))}
        observed = chronology.paired_source(retained, "strict_date_containment", -1, ["Migration"], [0, 1, 2])
        self.assertEqual(observed, dict(feature=[{0}, {1}], recording=[{2}], sites=[0, 1, 2]))

    def test_ambiguous_memberships(self):
        entries = [((name, -1, "Migration", "hearth"), {1})
                   for name in ("frozen_containment", "strict_date_containment")]
        with self.assertRaises(ValueError):
            chronology.canonical_memberships(entries)

    def test_aggregate_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "paired.sqlite"
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("create table paired_fit(scenario text,replicate integer,origin text,"
                           "status text,details text,arrays blob)")
                payload = io.BytesIO()
                np.savez(payload, contrast_mean=np.array([0.25]), contrast_covariance=np.array([[0.04]]))
                values = (-1, "0", "passed", json.dumps(dict(contrast_names=["Migration__I1_vs_R1a_Z284"])),
                          payload.getvalue())
                db.execute("insert into paired_fit values(?,?,?,?,?,?)", ("frozen_containment", *values))
            self.assertEqual(list(paired_rows(database)), [
                ("strict_date_containment", "0", -1, "Migration__I1_vs_R1a_Z284", 0.25, 0.2)])
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("insert into paired_fit values(?,?,?,?,?,?)", ("strict_date_containment", *values))
            with self.assertRaises(ValueError):
                list(paired_rows(database))


class DefinitionProvenanceTests(unittest.TestCase):
    def test_original_and_supplied_identities(self):
        digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
        inputs = dict(specification=digest("supplied specification"),
                      archaeological_coordinate_inventory=digest("supplied coordinates"),
                      archaeology_archive=digest("archaeological archive"))
        expected = dict(inputs, specification=digest("original specification"),
                        archaeological_coordinate_inventory=digest("original coordinates"))
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "definitions.tsv"
            with table.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(["path", "source_definition_sha256", "software_definition_sha256"])
                for field, name in (("specification", "analysis/specification.json"),
                                    ("archaeological_coordinate_inventory", "results/supporting_data/archaeological_coordinates.tsv")):
                    writer.writerow([name, expected[field], inputs[field]])
            with patch.object(public_mannaberg, "DEFINITION_VERSIONS", table):
                self.assertEqual(public_mannaberg.historical_input_hashes(inputs), expected)
                self.assertEqual(public_mannaberg.historical_input_hashes(expected), expected)
                with self.assertRaises(ValueError):
                    public_mannaberg.historical_input_hashes(dict(inputs, specification=digest("unknown")))


if __name__ == "__main__":
    unittest.main()
