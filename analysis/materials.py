"""Classifies reported dated material separately from its archaeological activity."""

RULES_VERSION = "2026-11-30"

SHORT_LIVED_MATERIALS = frozenset((
    "förkolnat frö", "frö (ej förkolnat)", "sädeskorn", "hasselnötsskal",
))
TERRESTRIAL_FRAGMENT_TAXA = frozenset((
    "hassel", "hasselskal", "obränd hasselnöt", "ekollon", "nöt",
    "kottefjäll", "kottefjäll gran",
))
REPORTED_CHARRED_PLANT_PARTS = frozenset((
    ("förkolnad rotknöl", "filipendula vulgaris"),
    ("förkolnade ört- och gräsfragment", "ört/strån"),
    ("förkolnad rottråd", "rottråd"),
))
WOOD_MATERIALS = frozenset((
    "träkol", "trä", "bark", "kol i järn", "träkol och kottefjäll",
))


def material_dating_properties(material, species):
    """Resolves explicit material and taxon labels without dating an activity.

    Generic shell fragments, unspecified roots and unresolved mixtures remain
    subject to material review. Report corrections, contextual holds and
    uncertainty about residual or intrusive material are assessed separately.
    """
    material = (material or "").strip().casefold()
    species = (species or "").strip().casefold()
    short = (
        material in SHORT_LIVED_MATERIALS
        or material == "skalfragment" and species in TERRESTRIAL_FRAGMENT_TAXA
        or (material, species) in REPORTED_CHARRED_PLANT_PARTS
        or material == "växtdelar"
        and any(t in species for t in ("korn", "vete", "havre", "råg", "hasselnöt"))
    )
    if short:
        return 1, "short_lived_terrestrial"
    if material in WOOD_MATERIALS:
        return 0, "possible_inbuilt_age"
    return 0, "reservoir_or_material_review_needed"


def frozen_material_dating_properties(material, species):
    """Reconstructs the material rule of the original, checksum-verified panels.

    This rule is retained solely to verify the original source inventory.
    The measurements use the separately recorded material-classification rules dated 30 November 2026.
    """
    material, species = material.lower(), species.lower()
    short = int(
        material in ("förkolnat frö", "frö (ej förkolnat)")
        or material == "växtdelar"
        and any(t in species for t in ("korn", "vete", "havre", "råg", "hasselnöt"))
    )
    risk = (
        "short_lived_terrestrial" if short else
        "possible_inbuilt_age" if material in ("träkol", "trä", "bark", "kol i järn")
        else "reservoir_or_material_review_needed"
    )
    return short, risk


def material_rule_identity():
    """Identifies the implementation used for the derived material layer."""
    import hashlib
    from pathlib import Path

    return dict(version=RULES_VERSION,
                implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def material_decision(material, species, old_short, old_risk, reasons, disposition):
    """Records the change permitted by the dated material-classification rules."""
    if (not reasons) != (disposition == "eligible_reported_context"):
        raise ValueError("Original eligibility and withholding reasons disagree")
    short, risk = material_dating_properties(material, species)
    remaining = list(reasons)
    if risk == "reservoir_or_material_review_needed":
        if "material_reservoir_not_resolved" not in remaining:
            remaining.append("material_reservoir_not_resolved")
    else:
        remaining = [reason for reason in remaining if reason != "material_reservoir_not_resolved"]
    revised_disposition = "withheld" if remaining else "eligible_reported_context"
    if (short, risk, remaining, revised_disposition) == (old_short, old_risk, reasons, disposition):
        return None
    return dict(
        source_classification=dict(short_lived=old_short, dating_risk=old_risk,
                                   reasons=reasons, disposition=disposition),
        reclassified=dict(short_lived=short, dating_risk=risk,
                          reasons=remaining, disposition=revised_disposition),
    )


def verify_material_assertions(database, metadata):
    """Verifies derived classifications and decisions against the source assertions."""
    import json
    from itertools import zip_longest

    source = database.execute("select * from assertions order by assertion_id")
    derived = database.execute("select * from material_assertions order by assertion_id")
    columns = [column[0] for column in source.description]
    if columns != [column[0] for column in derived.description]:
        raise ValueError("Derived material schema differs from the source assertions")
    decisions = {}
    for original_row, derived_row in zip_longest(source, derived):
        if original_row is None or derived_row is None:
            raise ValueError("Derived material layer has different assertion identities")
        original = dict(zip(columns, original_row, strict=True))
        observed = dict(zip(columns, derived_row, strict=True))
        decision = material_decision(
            original["material"], original["species"], original["short_lived"],
            original["dating_risk"], json.loads(original["reasons"]), original["disposition"],
        )
        expected = dict(original)
        expected["reasons"] = json.loads(expected["reasons"])
        observed["reasons"] = json.loads(observed["reasons"])
        if decision is not None:
            expected.update(decision["reclassified"])
            decisions[original["assertion_id"]] = decision
        if expected != observed:
            raise ValueError("Derived material classification differs: " + original["assertion_id"])
    recorded = {}
    for aid, raw in database.execute("select assertion_id,decision_json from material_decisions"):
        decision = json.loads(raw)
        if set(decision) == {"original", "current"}:
            decision = dict(source_classification=decision["original"],
                            reclassified=decision["current"])
        if aid in recorded:
            raise ValueError("Duplicate derived material decision: " + aid)
        recorded[aid] = decision
    if recorded != decisions or metadata.get("changed_assertions") != len(decisions):
        raise ValueError("Derived material decisions differ from the source assertions")


def prepare_material_assertions(database):
    """Applies the material-classification rules dated 30 November 2026 while retaining the source panel tables.

    Only the material-review withholding reason may change. Source comments,
    laboratory conflicts, chronology, locations and all other grounds remain.
    Report-specific corrections are applied separately during measurement."""
    import json

    database.execute("create table material_assertions as select * from assertions")
    database.execute(
        "create unique index material_assertions_identity on material_assertions(assertion_id)"
    )
    database.execute(
        "create table material_decisions(assertion_id text primary key, decision_json text not null)"
    )
    cursor = database.execute(
        "select assertion_id,material,species,short_lived,dating_risk,reasons,disposition "
        "from assertions order by assertion_id"
    )
    rows = cursor.fetchall()
    changes = 0
    for aid, material, species, old_short, old_risk, reasons_json, disposition in rows:
        decision = material_decision(material, species, old_short, old_risk,
                                     json.loads(reasons_json), disposition)
        if decision is None:
            continue
        revised = decision["reclassified"]
        short, risk = revised["short_lived"], revised["dating_risk"]
        remaining, new_disposition = revised["reasons"], revised["disposition"]
        database.execute(
            "update material_assertions set short_lived=?,dating_risk=?,reasons=?,"
            "disposition=? where assertion_id=?",
            (short, risk, json.dumps(remaining), new_disposition, aid),
        )
        database.execute("insert into material_decisions values(?,?)",
                         (aid, json.dumps(decision, ensure_ascii=False)))
        changes += 1
    metadata = dict(
        **material_rule_identity(), assertion_table="material_assertions",
        changed_assertions=changes, original_assertion_table="assertions",
        original_panel_tables="Panel membership follows the original assertion classifications; material reclassification is recorded separately.",
    )
    database.execute("insert into metadata values(?,?)",
                     ("material_classification", json.dumps(metadata, ensure_ascii=False)))
    return metadata


def material_assertion_table(database):
    """Selects a declared derived layer, or the explicitly original inventory."""
    import json

    tables = {row[0] for row in database.execute(
        "select name from sqlite_master where type='table'"
    )}
    if "metadata" not in tables:
        raise ValueError("Archaeological database has no source metadata")
    row = database.execute(
        "select value from metadata where key='material_classification'"
    ).fetchone()
    has_table = "material_assertions" in tables
    if row is None and not has_table:
        return "assertions"
    if row is None or not has_table or "material_decisions" not in tables:
        raise ValueError("Incomplete derived material layer")
    metadata = json.loads(row[0])
    identity = material_rule_identity()
    retained_implementations = {
        "975ed03093de831a0407c8264fbea501a812b1040c50bfc2ee2a64803dcc690e",
        "b93948c293c0753582b31bbcdae13706c6307882f5a373b7626f3a080d30a132",
        identity["implementation_sha256"],
    }
    if (metadata.get("assertion_table") != "material_assertions"
            or metadata.get("version") != RULES_VERSION
            or metadata.get("implementation_sha256") not in retained_implementations):
        raise ValueError("Derived material layer uses a different classification implementation")
    verify_material_assertions(database, metadata)
    return "material_assertions"
