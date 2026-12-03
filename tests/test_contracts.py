"""Consistency checks for date interpretation, archaeological measurement and likelihood calculations."""
import itertools
import math
import unittest
import numpy as np
from scipy.special import logsumexp
from analysis.dates import overlaps_period
from analysis.landscapes import measure_landscapes
from analysis.measure import material_dating_properties
from analysis.model import LabelMixture


class Calendar:
    def distribution(self, age, error):
        return np.array([5.0]), np.array([1.0])


def fixture(proximities=(0.9, 0.9, 0.1)):
    sites, geometry, rows = {}, [], []
    for i, value in enumerate(proximities):
        sid = str(i)
        longitude = math.degrees(-50 * math.log(value) / 6371.0088)
        sites[sid] = dict(latitude=0, longitude=longitude, source_uncertainty_m=0,
                          position_group=sid)
        geometry.append(dict(site_id=sid, position_id=sid, latitude=0, longitude=longitude))
        rows.append(dict(site_id=sid, calibration_key=sid, age=100, error=10, family="feature"))
    return dict(sites=sites, geometry=geometry, rows=rows)


def measured(pool, positions=None, families=None, **kwargs):
    families = ["feature"] if families is None else families
    size = len(families)
    basis = dict(center=[0]*size, scale=[1]*size,
                 loadings=np.eye(size).tolist(), eigenvalues=[1]*size)
    return measure_landscapes(
        pool, [("period", 0, 10)], families, Calendar(), 73, {},
        [dict(lat=0, lon=0)] if positions is None else positions, basis, n=3, **kwargs
    )


class DateMembership(unittest.TestCase):
    def test_points_boundaries_and_intervals(self):
        for bounds, expected in [
            ([100, 100], True), ([1, 1], True), ([400, 400], False),
            ([0, 1], False), ([0, 2], True), ([399, 401], True),
            ([400, 500], False), (None, False), ([], False), ([None, 100], False)
        ]:
            with self.subTest(bounds=bounds):
                self.assertEqual(overlaps_period(bounds, 1, 400), expected)

    def test_invalid_assertions_are_not_silently_plotted(self):
        for bounds in ([10, 2], [float("nan"), 20], ["100", "200"], [1]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                overlaps_period(bounds, 1, 400)


class SourceEventDates(unittest.TestCase):
    def test_labelled_year_last_dates_and_invalid_components(self):
        from analysis.event_dates import augment_labelled_calendar_years
        for text, birth, death in (
            ("b.11 Dec 1779 d.17 nov 1820", 1779, 1820),
            ("föddes 14 mars 1779", 1779, None),
            ("b.4/22/1887", 1887, None),
            ("b.4/5/1779", 1779, None),
            ("b.31 Apr 1779", None, None),
            ("baptised 11 Dec 1779", None, None),
            ("1779–1820", None, None),
            ("b.14 Mar 1779–80", None, None),
        ):
            with self.subTest(text=text):
                value = dict(birth=[], death=[], approximate_or_uncertain=False,
                    labelled_range_expressions={}, chronology_conflict=False,
                    explicit_birth_year=None, explicit_death_year=None)
                result = augment_labelled_calendar_years(
                    text, value, 110, r"(?:1[0-9]{3}|20[0-2][0-9])")
                self.assertEqual(result["explicit_birth_year"], birth)
                self.assertEqual(result["explicit_death_year"], death)

    def test_reviews_preserve_event_role_and_verify_source_version(self):
        from analysis.event_dates import source_event_reviews
        manual = {"decisions": [{"decision_id": "example", "record_ids": ["record"],
                                 "evidence_locator": "source record"}]}
        rules = dict(source_archive_sha256="a" * 64,
            source_decision_member_sha256="b" * 64,
            decisions=[dict(decision_id="example", event="death",
                            status="source_date_discrepancy_unresolved")])
        rows = source_event_reviews(manual, rules, "a" * 64, "b" * 64)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event"], "death")
        self.assertEqual(rows[0]["record_id"], "record")
        with self.assertRaises(ValueError):
            source_event_reviews(manual, rules, "c" * 64, "b" * 64)
        with self.assertRaises(ValueError):
            source_event_reviews(manual, rules, "a" * 64, "c" * 64)


class CoordinateDestinations(unittest.TestCase):
    def test_derived_output_collisions_are_rejected(self):
        from analysis.coordinates import export_paths
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("archaeological_coordinates.tsv", "inventory.json"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    export_paths(root / name, [])
            paths = export_paths(root / "full.tsv", [])
            self.assertEqual(len(set(paths)), 3)
            self.assertFalse(any(p.exists() for p in paths))

    def test_source_alias_is_rejected_without_changing_source(self):
        from analysis.coordinates import export_paths
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.tsv"
            source.write_bytes(b"retained input")
            with self.assertRaises(ValueError):
                export_paths(source, [source])
            self.assertEqual(source.read_bytes(), b"retained input")


class MeasurementContract(unittest.TestCase):
    def test_empty_observed_universe(self):
        arrays, metadata = measured(fixture(()), origin_weights=[1])
        self.assertTrue(np.all(arrays["proximity_draws"] == 0))
        self.assertTrue(np.all(arrays["nearest_site"] == -1))
        self.assertEqual(metadata["draw_support_quantiles"], [[0], [0], [0]])

    def test_one_site_and_an_empty_family(self):
        arrays, metadata = measured(fixture((0.8,)), families=["feature", "absent"],
                                    origin_weights=[1])
        np.testing.assert_allclose(arrays["proximity_draws"][..., 0], 0.8, atol=1e-13)
        np.testing.assert_array_equal(arrays["proximity_draws"][..., 1], 0)
        self.assertAlmostEqual(metadata["nearest_gap_contribution"]["0"], 0.4)
        removed, _ = measured(fixture((0.8,)), omitted_sites=["0"])
        np.testing.assert_array_equal(removed["proximity_draws"], 0)

    def test_redundant_pair_has_joint_influence(self):
        _, metadata = measured(fixture(), origin_weights=[1], candidate_pairs=[("0", "1")])
        self.assertAlmostEqual(metadata["nearest_gap_contribution"]["0"], 0)
        self.assertAlmostEqual(metadata["nearest_gap_contribution"]["1"], 0)
        self.assertAlmostEqual(metadata["joint_gap_contribution"][0]["contribution"], 0.8)

    def test_pair_contributions_equal_explicit_remeasurement(self):
        pool = fixture((0.95, 0.95, 0.7, 0.4))
        # One assay asserted in two families must share its date allocation.
        pool["rows"].append(dict(pool["rows"][2], family="reference"))
        origins = [dict(lat=0, lon=0), dict(lat=0.3, lon=0.7), dict(lat=1, lon=1)]
        weights = np.array([0.2, 0.5, 0.3])
        pairs = list(itertools.combinations(pool["sites"], 2))
        arrays, metadata = measured(pool, origins, ["feature", "reference"],
                                    origin_weights=weights, candidate_pairs=pairs)
        for row in metadata["joint_gap_contribution"]:
            removed, _ = measured(pool, origins, ["feature", "reference"],
                                   omitted_sites=row["sites"])
            loss = arrays["proximity_draws"] - removed["proximity_draws"]
            expected = float(np.average(loss.mean(axis=(0, 2, 3)), weights=weights))
            with self.subTest(pair=row["sites"]):
                self.assertAlmostEqual(row["contribution"], expected, places=13)

    def test_measurement_is_unchanged_by_influence_calculation(self):
        plain, _ = measured(fixture())
        nominated, _ = measured(fixture(), origin_weights=[1], candidate_pairs=[("0", "1")])
        for key in plain:
            np.testing.assert_array_equal(plain[key], nominated[key])


class SharedAssays(unittest.TestCase):
    def test_shared_dates_and_duplicate_assertion_invariance(self):
        class BoundaryDates:
            def distribution(self, age, error):
                return np.array([-1,1]), np.array([.5,.5])
        pool=fixture((.8,))
        pool["rows"].append(dict(pool["rows"][0],family="reference"))
        def measure(p):
            return measure_landscapes(p,[("early",-2,0),("late",0,2)],
                ["feature","reference"],BoundaryDates(),73,{},[dict(lat=0,lon=0)],
                dict(center=[0,0],scale=[1,1],loadings=[[1],[1]],eigenvalues=[1]),n=64)[0]
        original=measure(pool)
        np.testing.assert_array_equal(original["proximity_draws"][...,0],original["proximity_draws"][...,1])
        self.assertTrue(np.all((original["proximity_draws"]>0).sum(axis=2)==1))
        pool["rows"].append(dict(pool["rows"][0]))
        repeated=measure(pool)
        for key in original:np.testing.assert_array_equal(original[key],repeated[key])


class ReconciledAncientBranch(unittest.TestCase):
    def test_conflicts_are_not_overruled_by_priority(self):
        from analysis.ancient import reconciled_plot_branch
        person=dict(path_conflict=False,broad_parent_conflict=False,
                    qualified_targets=["I1","I1_Z58"],reported_broad_parents=["I1"])
        self.assertEqual(reconciled_plot_branch(person),"I1_Z58")
        self.assertEqual(reconciled_plot_branch(dict(person,path_conflict=True)),"other_or_unresolved")
        self.assertEqual(reconciled_plot_branch(dict(person,broad_parent_conflict=True)),"other_or_unresolved")
        self.assertEqual(reconciled_plot_branch(dict(person,qualified_targets=[])),"I1")
        self.assertEqual(reconciled_plot_branch(None),"other_or_unresolved")


class RegistrySourceExtensions(unittest.TestCase):
    def test_geometry_checksum_and_coordinate_reference_are_required(self):
        import hashlib
        import struct
        from shapely.geometry import Point
        from analysis.native_registry import native_geometry

        raw = b"GP\x00\x01" + struct.pack("<i", 3006) + Point(550000, 6550000).wkb
        row = dict(geopackage_blob_hex=raw.hex(), blob_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(native_geometry(row).x, 550000)
        with self.assertRaises(ValueError):
            native_geometry(dict(row, blob_sha256="0" * 64))
        wrong_crs = raw[:4] + struct.pack("<i", 4326) + raw[8:]
        with self.assertRaises(ValueError):
            native_geometry(dict(geopackage_blob_hex=wrong_crs.hex(),
                                 blob_sha256=hashlib.sha256(wrong_crs).hexdigest()))

    def test_context_descriptions_cannot_admit_a_withheld_record(self):
        from analysis.measure import apply_context_metadata

        row = dict(assertion_id="C14:test", context_raw="härd", evidence_group="source A",
                   date_relation="reported context", disposition="withheld",
                   reasons='["source_comment_requires_adjudication"]', feature_id="hearth")
        item = dict(assertion_id="C14:test", expected={"context_raw": "härd"},
                    updates={"context_raw": "härd?"}, source_id="Published context catalogue")
        result = apply_context_metadata([dict(row)], [item])[0]
        self.assertEqual(result["context_raw"], "härd?")
        for key in ("disposition", "reasons", "feature_id"):
            self.assertEqual(result[key], row[key])
        self.assertEqual(apply_context_metadata([result], [item])[0], result)
        with self.assertRaises(ValueError):
            apply_context_metadata([dict(row)], [dict(item, updates={"disposition": "eligible_reported_context"},
                                                     expected={"disposition": "withheld"})])
        with self.assertRaises(ValueError):
            apply_context_metadata([dict(row)], [item, item])
        with self.assertRaises(ValueError):
            apply_context_metadata([dict(row)], [dict(item, expected={"context_raw": "grop"})])



class HistoricalChronologySources(unittest.TestCase):
    def test_old_quantiles_survive_additions_withholding_and_reordering(self):
        from analysis.historical_sources import reference_quantiles

        original = ["lab:a", "lab:c", "lab:e"]
        expected = np.array([
            np.random.default_rng(np.random.SeedSequence([2026110620, r])).random(3)
            for r in range(64)
        ])
        current = reference_quantiles(original, ["lab:a", "lab:b", "lab:e"])
        np.testing.assert_array_equal(current[:, [0, 2]], expected[:, [0, 2]])
        other = reference_quantiles(original, ["lab:b", "lab:d"])
        np.testing.assert_array_equal(current[:, 1], other[:, 0])
        self.assertFalse(np.array_equal(current[:, 1], other[:, 1]))
        with self.assertRaises(ValueError):
            reference_quantiles(original, ["lab:e", "lab:a"])
        with self.assertRaises(ValueError):
            reference_quantiles(["lab:a", "lab:a"], ["lab:a"])

    def test_empirical_run_rejects_original_benchmark_preparation(self):
        import json
        import tempfile
        from pathlib import Path
        from analysis.historical_sources import load_prepared

        with tempfile.TemporaryDirectory(prefix="sclara_chronology_") as folder:
            output = Path(folder)
            (output / "preparation.json").write_text(json.dumps({"fixture_checks": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prepare-empirical"):
                load_prepared(output)



class HistoricalSourceStreams(unittest.TestCase):
    def test_shared_stream_is_stable_and_validates_its_source(self):
        import copy
        from analysis.historical_sources import source_position_draws

        geometry = [dict(position_id="old", site_id="s", latitude=59.0, longitude=17.0),
                    dict(position_id="new", site_id="t", latitude=60.0, longitude=18.0)]
        sites = {"s": {"source_uncertainty_m": 1}, "t": {"source_uncertainty_m": 30}}
        current = {"posthole_hearth": {"archaeological_position_stream_ids": ["old"]},
                   "common": {"position_streams": {"old": [59.0, 17.0, 1, "original"]}}}
        first, added = source_position_draws(geometry, sites, current)
        second, repeated = source_position_draws(list(reversed(geometry)), sites, current)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(added, repeated)
        moved = copy.deepcopy(geometry)
        moved[0]["latitude"] = 59.01
        with self.assertRaisesRegex(ValueError, "coordinate"):
            source_position_draws(moved, sites, current)
        with self.assertRaisesRegex(ValueError, "radius"):
            source_position_draws(geometry, dict(sites, s={"source_uncertainty_m": 10}), current)



class EmbeddedSourceFields(unittest.TestCase):
    def test_reviewed_charcoal_does_not_remain_a_short_lived_seed(self):
        from analysis.measure import apply_embedded_source_fields

        record = dict(lab_id="Ua-test", context_id="A1", material="frö (ej förkolnat)",
                      species="tall", short_lived=1, dating_risk="short_lived_terrestrial",
                      disposition="eligible_reported_context", source_row_json='{"material":"seed"}')
        decision = dict(material="träkol", short_lived=0, reason="Published wood analysis and laboratory certificate")
        result = apply_embedded_source_fields(record, decision)
        self.assertEqual((result["material"], result["short_lived"], result["dating_risk"]),
                         ("träkol", 0, "possible_inbuilt_age"))
        self.assertEqual(result["source_row_json"], record["source_row_json"])
        self.assertEqual(result["disposition"], record["disposition"])
        self.assertEqual(record["material"], "frö (ej förkolnat)")
        self.assertEqual(result["embedded_source_review"]["prior_values"]["material"], record["material"])
        with self.assertRaisesRegex(ValueError, "disagree"):
            apply_embedded_source_fields(record, dict(decision, short_lived=1))

    def test_reviewed_context_and_alias_preserve_source_values(self):
        from analysis.measure import apply_embedded_source_fields

        record = dict(lab_id="Beta-197057", context_id="A2", source_row_json="original catalogue")
        decision = dict(lab_id="Beta-179057", context_id="A109", source_context_alias="catalogue A2")
        result = apply_embedded_source_fields(record, decision)
        self.assertEqual((result["lab_id"], result["context_id"]), ("Beta-179057", "A109"))
        self.assertEqual(record["context_id"], "A2")
        self.assertEqual(result["source_row_json"], "original catalogue")


class SourceGeometrySelection(unittest.TestCase):
    def test_selected_area_preserves_registry_evidence_and_uncertainty(self):
        import copy
        from analysis.measure import apply_geometry_adjudications

        sites = {"north": dict(longitude=17.91, latitude=59.42, easting=665100,
                               northing=6590600, geometry_radius_m=50,
                               source_uncertainty_m=1, position_group="old")}
        geometry = [
            dict(position_id="north:1", site_id="north", longitude=17.9,
                 latitude=59.4, easting=665000, northing=6590500,
                 geometry_radius_m=10, within_site_weight=.5),
            dict(position_id="north:2", site_id="north", longitude=17.92,
                 latitude=59.43, easting=665200, northing=6590700,
                 geometry_radius_m=20, within_site_weight=.5),
        ]
        original = copy.deepcopy((sites, geometry))
        decision = dict(site_id="north", expected_geometry=copy.deepcopy(geometry),
                        retained_position_ids=["north:2"], source_id="Published excavation plan")
        result, chosen = apply_geometry_adjudications(sites, geometry, [decision])
        self.assertEqual((sites, geometry), original)
        self.assertEqual([g["position_id"] for g in chosen], ["north:2"])
        self.assertEqual(chosen[0]["within_site_weight"], 1)
        self.assertEqual(result["north"]["source_uncertainty_m"], 1)
        self.assertEqual(result["north"]["longitude"], geometry[1]["longitude"])
        self.assertEqual(result["north"]["geometry_radius_m"], 20)
        self.assertEqual(apply_geometry_adjudications(result, chosen, [decision]), (result, chosen))

    def test_unmatched_or_altered_geometry_is_rejected(self):
        from analysis.measure import apply_geometry_adjudications

        sites = {"s": {}}
        g = dict(position_id="p", site_id="s", longitude=17, latitude=59,
                 easting=600000, northing=6500000, geometry_radius_m=10, within_site_weight=1)
        decision = dict(site_id="s", expected_geometry=[dict(g)],
                        retained_position_ids=["p"], source_id="Published plan")
        for changed in ([dict(g, longitude=18)], [dict(g, position_id="q")], []):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                apply_geometry_adjudications(sites, changed, [decision])
        with self.assertRaises(ValueError):
            apply_geometry_adjudications(sites, [g], [dict(decision, retained_position_ids=[])])


class SourceAdjudicationIdentity(unittest.TestCase):
    def test_source_decision_checksum_required_before_measurement(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from analysis.measure import read_adjudications

        with tempfile.TemporaryDirectory(prefix="sclara_ledger_") as folder:
            data = Path(folder)
            raw = b'{"records": [], "geometry_adjudications": []}'
            path = data / "adjudications.json"
            path.write_bytes(raw)
            specification = {"source_adjudications_sha256": hashlib.sha256(raw).hexdigest()}
            self.assertEqual(read_adjudications(data, specification),
                             {"records": [], "geometry_adjudications": []})
            path.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                read_adjudications(data, specification)

    def test_unspecified_source_version_is_rejected(self):
        import tempfile
        from pathlib import Path
        from analysis.measure import read_adjudications

        with tempfile.TemporaryDirectory(prefix="sclara_ledger_") as folder:
            data = Path(folder)
            (data / "adjudications.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_adjudications(data, {})


class MaterialRisk(unittest.TestCase):
    def test_material_layer_preserves_original_inventory_and_other_holds(self):
        import json
        import sqlite3
        from analysis.materials import prepare_material_assertions, material_assertion_table

        with sqlite3.connect(":memory:") as database:
            database.executescript(
                "create table metadata(key text primary key,value text);"
                "create table assertions(assertion_id text primary key,material text,"
                "species text,short_lived integer,dating_risk text,reasons text,disposition text,"
                "source_row_json text);"
            )
            review = "reservoir_or_material_review_needed"
            original = [
                ("resolved", "skalfragment", "hassel", 0, review,
                 '["material_reservoir_not_resolved"]', "withheld", "source A"),
                ("other_hold", "skalfragment", "hassel", 0, review,
                 '["source_comment_requires_adjudication","material_reservoir_not_resolved"]',
                 "withheld", "source B"),
                ("unknown", "skalfragment", "", 0, review,
                 '["material_reservoir_not_resolved","source_comment_requires_adjudication"]',
                 "withheld", "source C"),
                ("wood", "träkol", "hassel", 0, "possible_inbuilt_age", "[]",
                 "eligible_reported_context", "source D"),
            ]
            database.executemany("insert into assertions values(?,?,?,?,?,?,?,?)", original)
            self.assertEqual(material_assertion_table(database), "assertions")
            metadata = prepare_material_assertions(database)
            self.assertEqual(metadata["changed_assertions"], 2)
            self.assertEqual(database.execute("select * from assertions").fetchall(), original)
            self.assertEqual(material_assertion_table(database), "material_assertions")
            rows = {r[0]: r for r in database.execute("select * from material_assertions")}
            self.assertEqual(rows["resolved"][3:7],
                             (1, "short_lived_terrestrial", "[]", "eligible_reported_context"))
            self.assertEqual(json.loads(rows["other_hold"][5]),
                             ["source_comment_requires_adjudication"])
            self.assertEqual(rows["other_hold"][6], "withheld")
            self.assertEqual(rows["unknown"], original[2])
            self.assertEqual(rows["wood"], original[3])
            self.assertEqual([r[-1] for r in rows.values()], [r[-1] for r in original])
            database.execute("update metadata set value='{}' where key='material_classification'")
            with self.assertRaises(ValueError):
                material_assertion_table(database)

    def test_material_does_not_imply_activity_phase(self):
        self.assertEqual(material_dating_properties("sädeskorn", "skalkorn"),
                         (1, "short_lived_terrestrial"))
        self.assertEqual(material_dating_properties("hasselnötsskal", "hassel"),
                         (1, "short_lived_terrestrial"))
        self.assertEqual(material_dating_properties("träkol", "björk"),
                         (0, "possible_inbuilt_age"))
        self.assertEqual(material_dating_properties("ben", ""),
                         (0, "reservoir_or_material_review_needed"))


    def test_terrestrial_fragments_and_ambiguous_material(self):
        for species in ("hassel", "hasselskal", "obränd hasselnöt", "ekollon",
                        "nöt", "kottefjäll", "kottefjäll gran"):
            with self.subTest(species=species):
                self.assertEqual(material_dating_properties("skalfragment", species),
                                 (1, "short_lived_terrestrial"))
        for material, species in (("skalfragment", ""), ("skalfragment", "mussla"),
                                  ("skalfragment", "hassel och mussla"),
                                  ("växtdelar", "rottråd"), ("rot", "")):
            with self.subTest(material=material, species=species):
                self.assertEqual(material_dating_properties(material, species),
                                 (0, "reservoir_or_material_review_needed"))
        self.assertEqual(material_dating_properties("träkol", "hassel"),
                         (0, "possible_inbuilt_age"))

    def test_explicit_charred_plant_parts(self):
        for material, species in (("förkolnad rotknöl", "Filipendula vulgaris"),
                                  ("förkolnade ört- och gräsfragment", "ört/strån"),
                                  ("förkolnad rottråd", "rottråd")):
            with self.subTest(material=material, species=species):
                self.assertEqual(material_dating_properties(material, species),
                                 (1, "short_lived_terrestrial"))


class LocalityMixture(unittest.TestCase):
    def test_single_multiple_and_mixed_units(self):
        rng = np.random.default_rng(2001)
        for counts in ([1, 1, 1], [2, 3, 2], [1, 2, 1]):
            x = np.column_stack([np.ones(sum(counts)), rng.normal(size=sum(counts))])
            y = np.array([0, 1, 2])
            model = LabelMixture(x, y, counts, [2, 1], 3)
            coefficients = np.array([0.2, -0.3, 0.6, 0.4])
            logits = np.column_stack([np.zeros(len(x)), x @ coefficients.reshape(2, 2).T])
            probabilities = np.exp(logits - logsumexp(logits, axis=1)[:, None])
            expected, start = 0.0, 0
            for label, count in zip(y, counts):
                expected -= math.log(probabilities[start:start+count, label].mean())
                start += count
            expected += 0.5 * coefficients @ model.q @ coefficients
            self.assertAlmostEqual(model.evaluate(coefficients)[0], expected, places=13)


class TransportDiagnostics(unittest.TestCase):
    def test_equal_unit_weight_and_unrepresented_positions(self):
        from analysis.measure import common_transport_diagnostics
        first = np.array([1, -1, 0]) / np.sqrt(2)
        second = np.array([1, 1, -2]) / np.sqrt(6)
        coordinates = np.array([[1, 0], [-1, 0], [0, 2]])
        values = 0.5 + 0.1 * coordinates @ np.stack([first, second])
        values = np.vstack([values, [0.99, 0.01, 0.99]])
        arrays = dict(proximity_draws=values[None, :, None, :])
        cohort = dict(local=np.array([0, 1, 2]), counts=np.array([1, 2]))
        common = dict(periods=[["test", 0, 10]], families=["a", "b", "c"],
                      basis=dict(center=[0.1, 0.2, 0.3], scale=[1, 1, 1],
                                 loadings=first[:, None].tolist()))
        result = common_transport_diagnostics(arrays, cohort, common)
        # Coordinate variances under weights (1/2, 1/4, 1/4) are 11/16 and 12/16.
        self.assertAlmostEqual(result["periods"][0]["retained_variance_fraction"], 11 / 23)
        self.assertEqual(result["represented_positions"], 3)
        common["basis"]["loadings"] = np.stack([first, second], axis=1).tolist()
        result = common_transport_diagnostics(arrays, cohort, common)
        self.assertAlmostEqual(result["periods"][0]["retained_variance_fraction"], 1)

    def test_zero_variance_is_undefined(self):
        from analysis.measure import common_transport_diagnostics
        result = common_transport_diagnostics(
            dict(proximity_draws=np.zeros((2, 2, 1, 2))),
            dict(local=np.array([0, 1]), counts=np.array([1, 1])),
            dict(periods=[["empty", 0, 10]], families=["a", "b"],
                 basis=dict(center=[0, 0], scale=[1, 1], loadings=[[1], [0]])),
        )
        self.assertIsNone(result["periods"][0]["retained_variance_fraction"])
        self.assertEqual(result["periods"][0]["proximity_equivalent_coverage_fraction"], [0, 0])


class MigrationFigureRanges(unittest.TestCase):
    def test_migration_figure_matches_allocation_level_estimates(self):
        import csv
        import json
        from pathlib import Path

        results = Path(__file__).resolve().parents[1] / "results"
        summary = json.loads((results / "article/Swedish_demonstrations.json").read_text(encoding="utf-8"))
        table = results / "supporting_data/paired_date_and_source_pool_fits.csv"
        with table.open(encoding="utf-8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["contrast"] == "Migration__I1_vs_R1a_Z284"]
        groups = summary["Migration-period comparison"]
        self.assertEqual({(g["grid"], g["pool"]) for g in groups},
                         {(offset, pool) for offset in (0, 100000)
                          for pool in ("fixed_original_pool", "expanded_pool")})
        for group in groups:
            values = [float(r["conditional_mode"]) for r in rows
                      if r["record_pool"] == group["pool"] and int(r["grid_offset_m"]) == group["grid"]]
            self.assertEqual(len(values), 64)
            lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975])
            np.testing.assert_allclose(group["allocation_range"], [lower, upper], rtol=0, atol=1e-12)
            self.assertAlmostEqual(group["allocation_median"], median)


if __name__ == "__main__":
    unittest.main()
