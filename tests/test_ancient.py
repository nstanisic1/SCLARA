"""Checks whether date evidence supports a period-specific ancient sample screen."""
import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch
from analysis import ancient


class AncientDateQualification(unittest.TestCase):
    def test_reported_date_basis_requires_positive_support(self):
        cases = {"direct": "direct", "Direct: IntCal20": "direct",
                 "direct (published)": "direct", "context": "context",
                 "archaeological": "context", "not directly dated": "context",
                 "unknown": "unknown", "": "unknown", "NA": "unknown"}
        for reported, expected in cases.items():
            with self.subTest(reported=reported):
                self.assertEqual(ancient.qualified_date_basis(reported), expected)

    def test_direct_variant_requires_a_complete_source_locator(self):
        source = dict(source_id="Published.xlsx", sheet="Samples", row=2)
        variant = dict(date_basis="direct", source_row=source,
                       calendar_bounds=[-2100, -1900])
        self.assertTrue(ancient.direct_variant_overlaps(variant, [-2300, -1700]))
        for locator in [None, {}, dict(source, sheet=""), dict(source, row=0)]:
            with self.subTest(locator=locator):
                self.assertFalse(ancient.direct_variant_overlaps(
                    dict(variant, source_row=locator), [-2300, -1700]))

    def test_merged_context_date_does_not_certify_a_direct_period_date(self):
        cases = [
            ("direct", None, True), ("Direct", None, True),
            ("Direct: IntCal20", None, True), ("context", None, False),
            (None, None, False), ("", None, False), ("unknown", None, False),
            ("NA", None, False), ("not directly dated", None, False),
            ("archaeological", None, False), ("direct", "context", False),
            ("direct", "direct", True), ("context", "direct", True),
            ("unknown", "direct", True),
        ]
        for primary, secondary, expected in cases:
            with self.subTest(primary=primary, secondary=secondary):
                bounds = [-3000, -2500] if secondary else [-2100, -1900]
                source = dict(individual_id="EXAMPLE", source_id="Published.xlsx",
                              sheet="Samples", row=2, calendar_bounds=bounds,
                              mean_year=sum(bounds)/2, date_type=primary,
                              latitude=60., longitude=15.)
                identity = dict(period_windows={"Late_Neolithic": [-2300, -1700]},
                                McColl_observations=[source],
                                individuals=[dict(individual_id="EXAMPLE",
                                                  aliases=["EXAMPLE"], source_rows=[])])
                added = [] if secondary is None else [
                    dict(individual_id="EXAMPLE", date_basis=secondary,
                         source_row=dict(source_id="Dates.xlsx", sheet="Dates", row=2),
                         date_variants=[dict(name="other_source",
                                             calendar_bounds=[-2100, -1900],
                                             source_midpoint=-2000)])]
                selection = dict(qualification=dict(source_appraisals=[]))
                payloads = {
                    "identity_inventory.json": identity,
                    "branch_crosswalk.json": dict(calls=[], individuals=[
                        dict(individual_id="EXAMPLE", path_conflict=False,
                             broad_parent_conflict=False, qualified_targets=["I1"],
                             reported_broad_parents=["I1"])]),
                    "dated_observations.json": dict(observations=added),
                    "verified_assertions.json": dict(assertions=[]),
                }
                captured = {}
                with patch.object(ancient, "read", side_effect=lambda p: payloads[Path(p).name]), \
                     patch.object(ancient, "save", side_effect=lambda p, x: captured.update(value=x)), \
                     patch.object(ancient, "sha", return_value="example-source-hash"), \
                     contextlib.redirect_stdout(io.StringIO()):
                    ancient.build_eligibility(Path("example_sources"), Path("example_output"), selection)
                question = captured["value"]["individuals"][0]["questions"]["Late_Neolithic"]
                self.assertEqual(question["direct_dated_focal_screen_eligible"], expected)
                self.assertFalse(question["independent_validation_eligible"])


class AncientSourceCorrections(unittest.TestCase):
    def test_explicit_calendar_text_preserves_qualifications(self):
        cases = [
            ("2573-2140 calBCE", [-2573, -2140]),
            ("2573 – 2140 cal BCE", [-2573, -2140]),
            ("5885-5624 calBCE (6842 +- 68 BP, Ua-42118)", [-5885, -5624]),
            ("2573-2140 BP", None), ("2573-2140 BCE", None),
            ("2140-2573 calBCE", None), ("2573-0 calBCE", None),
            ("date unknown", None), ("2573-2140 calCE", None),
            ("2573-2140 calBCE; approximate", None),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                source = dict(source_id="Example.xlsx", sheet="Dates", row=2,
                              calendar_bounds=None, raw_date=text,
                              date_type="unknown")
                value = ancient.calendar_text_variant(source)
                self.assertEqual(None if value is None else value["calendar_bounds"], expected)
                if value:
                    self.assertEqual(value["reported_text"], text)
                    self.assertEqual(value["date_basis"], "unknown")
                    self.assertIsNone(value["source_midpoint"])
                    self.assertIsNone(value["confidence_level"])
        self.assertIsNone(ancient.calendar_text_variant(
            dict(calendar_bounds=[-2300, -1700], raw_date="2573-2140 calBCE")))

    def test_reviewed_location_preserves_the_reported_assertion(self):
        source = dict(source_id="Example.xlsx", sheet="Samples", row=2)
        row = dict(source_row=source, latitude=60., longitude=15.)
        review = dict(individual_id="EXAMPLE", expected_source_row=source,
                      expected_latitude=60., expected_longitude=15.,
                      variant=dict(latitude_decimal=59., longitude_decimal=16.,
                                   geographical_meaning="Site representative"))
        observed = {"EXAMPLE": row}
        ancient.apply_observation_reviews(observed, dict(coordinates=[review], dates=[]))
        self.assertEqual((row["latitude"], row["longitude"]), (59., 16.))
        self.assertEqual(row["reported_geography"],
                         dict(latitude=60., longitude=15., source_row=source))
        self.assertEqual(row["source_row"], source)

    def test_changed_source_location_does_not_receive_an_old_review(self):
        source = dict(source_id="Example.xlsx", sheet="Samples", row=2)
        review = dict(individual_id="EXAMPLE", expected_source_row=source,
                      expected_latitude=60., expected_longitude=15.,
                      variant=dict(latitude_decimal=59., longitude_decimal=16.))
        observed = {"EXAMPLE": dict(source_row=source, latitude=61., longitude=15.)}
        with self.assertRaisesRegex(ValueError, "does not match its source assertion"):
            ancient.apply_observation_reviews(observed, dict(coordinates=[review], dates=[]))
        self.assertEqual(observed["EXAMPLE"]["latitude"], 61.)

    def test_selected_date_keeps_the_superseded_date_out_of_period_membership(self):
        source = dict(source_id="Example.xlsx", sheet="Samples", row=2)
        original = dict(name="compilation", calendar_bounds=[-2100, -1900])
        row = dict(source_row=source, calendar_bounds=[-2100, -1900],
                   mean_year=-2000, date_variants=[original])
        variant = dict(name="original_publication", calendar_bounds=[-3000, -2500],
                       source_midpoint=None, date_basis="direct",
                       source_row=dict(source_id="Example publication", sheet="Table 1",
                                       row_label="EXAMPLE"),
                       source_doi="example-source", qualification="Published individual date.")
        review = dict(individual_id="EXAMPLE", expected_source_row=source,
                      expected_calendar_bounds=[-2100, -1900], variant=variant)
        ancient.apply_observation_reviews({"EXAMPLE": row},
                                         dict(coordinates=[], dates=[review]))
        self.assertEqual(row["reported_calendar_bounds"], [-2100, -1900])
        self.assertEqual(row["reported_mean_year"], -2000)
        self.assertEqual(row["date_variants"][0]["calendar_bounds"], [-2100, -1900])
        self.assertFalse(row["date_variants"][0]["period_membership_eligible"])
        active = ancient.period_date_variants(row)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["calendar_bounds"], [-3000, -2500])
        self.assertFalse(ancient.direct_variant_overlaps(active[0], [-2300, -1700]))
        self.assertTrue(ancient.direct_variant_overlaps(active[0], [-3100, -2400]))

    def test_original_publication_identity_date_links_are_retained(self):
        import json
        reviews = json.loads(Path(ancient.__file__).with_name(
            "ancient_source_reviews.json").read_text(encoding="utf-8"))
        expected = {
            "ajv54": ("Beta-423308", [-2900, -2680], 4280, 30),
            "ros3": ("Beta-423311", [-3330, -2930], 4440, 30),
            "ros005": ("Beta-423313", [-3090, -2920], 4390, 30),
        }
        actual = {row["individual_id"]: (
            row["variant"]["laboratory_id"], row["variant"]["calendar_bounds"],
            row["variant"]["radiocarbon_age_BP"], row["variant"]["radiocarbon_sd_BP"])
            for row in reviews["dates"]}
        self.assertEqual(actual, expected)
