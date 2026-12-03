"""Retains years in explicitly labelled day–month–year source assertions.

The parser records source assertions. It does not authenticate a genealogy,
convert historical calendars, or infer a full date from ambiguous components.
"""

import re
import unicodedata


MONTHS = {
    "jan": 1, "january": 1, "januari": 1,
    "feb": 2, "february": 2, "februari": 2,
    "mar": 3, "march": 3, "mars": 3,
    "apr": 4, "april": 4,
    "may": 5, "maj": 5,
    "jun": 6, "june": 6, "juni": 6,
    "jul": 7, "july": 7, "juli": 7,
    "aug": 8, "august": 8, "augusti": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "okt": 10, "oktober": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def augment_labelled_calendar_years(text, value, maximum, year_pattern):
    """Extends an existing event summary while preserving its source evidence."""
    text = unicodedata.normalize("NFKC", text or "")
    qualifiers = r"ca|cirka|c|abt|about|omkring|est|circa"
    roles = {
        "birth": r"b(?:orn)?|f|född|fodd|föddes",
        "death": r"d(?:ied)?|död|dod|avliden",
    }
    months = "|".join(sorted(MONTHS, key=lambda x: (-len(x), x)))
    days_in_month = (0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    assertions = []
    for role, labels in roles.items():
        prefix = (r"(?<!\w)(?:" + labels + r")\s*[.:]?\s*"
                  r"(?:(?P<qualifier>" + qualifiers + r")\.?\s*)?")
        named = (prefix + r"(?P<day>\d{1,2})\s*(?P<month>" + months + r")"
                 r"\.?\s*(?P<year>" + year_pattern + r")(?!\d)")
        numeric = (prefix + r"(?P<first>\d{1,2})\s*(?P<separator>[./-])\s*"
                   r"(?P<second>\d{1,2})\s*(?P=separator)\s*"
                   r"(?P<year>" + year_pattern + r")(?!\d)")
        for pattern, kind in [(named, "named_month"), (numeric, "numeric_components")]:
            for match in re.finditer(pattern, text, re.I):
                year = int(match.group("year"))
                if kind == "named_month":
                    month = MONTHS[match.group("month").casefold()]
                    day = int(match.group("day"))
                    possibilities = {(month, day)} if 1 <= day <= days_in_month[month] else set()
                    order = "day_named_month_year"
                else:
                    first, second = int(match.group("first")), int(match.group("second"))
                    possibilities = {(month, day) for month, day in [(first, second), (second, first)]
                                     if 1 <= month <= 12 and 1 <= day <= days_in_month[month]}
                    order = "unresolved_day_month_order" if len(possibilities) > 1 else "order_not_used_for_year"
                if not possibilities:
                    continue
                value[role] = sorted(set(value[role]) | {year})
                assertions.append({"role": role, "source_expression": match.group(0), "year": year,
                                   "component_order": order,
                                   "calendar_validation": "ordinary month-day bounds; historical calendar not inferred"})
                if match.group("qualifier"):
                    value["approximate_or_uncertain"] = True
                tail = text[match.end():]
                year_range = re.match(r"\s*[-–—]\s*(?:\d{4}|\d{2})(?!\w)", tail)
                if year_range:
                    remainder = tail[year_range.end():]
                    continued_named_date = re.match(r"\s*(?:" + months + r")\.?\s*" + year_pattern, remainder, re.I)
                    continued_numeric_date = re.match(r"\s*[./-]\s*\d{1,2}\s*[./-]\s*" + year_pattern, remainder)
                    if continued_named_date or continued_numeric_date:
                        year_range = None
                if year_range:
                    expressions = value["labelled_range_expressions"].setdefault(role, [])
                    expression = text[match.start():match.end() + year_range.end()]
                    if expression not in expressions:
                        expressions.append(expression)
                    value["approximate_or_uncertain"] = True
    if assertions:
        value["source_calendar_date_assertions"] = assertions
        for role in roles:
            years = value[role]
            value["explicit_" + role + "_year"] = (
                years[0] if len(years) == 1 and role not in value["labelled_range_expressions"] else None
            )
        value["chronology_conflict"] = len(value["birth"]) > 1 or len(value["death"]) > 1
        birth, death = value["explicit_birth_year"], value["explicit_death_year"]
        if birth is not None and death is not None:
            value["chronology_conflict"] |= not 0 <= death - birth <= maximum
    return value


def source_event_reviews(manual, rules, archive_sha256, member_sha256):
    """Resolves event-specific review rules against their exact source version."""
    if (archive_sha256 != rules["source_archive_sha256"]
            or member_sha256 != rules["source_decision_member_sha256"]):
        raise ValueError("Source-event review rules refer to a different source version")
    decisions = {item["decision_id"]: item for item in manual["decisions"]}
    if len(decisions) != len(manual["decisions"]):
        raise ValueError("Duplicate source decision identifiers")
    reviews = []
    identities = set()
    for rule in rules["decisions"]:
        if rule["event"] not in ("birth", "death"):
            raise ValueError("An event review must identify birth or death")
        if rule["decision_id"] not in decisions:
            raise ValueError("Unknown source decision in event review")
        decision = decisions[rule["decision_id"]]
        for record_id in decision["record_ids"]:
            identity = (record_id, rule["event"], rule["decision_id"])
            if identity in identities:
                raise ValueError("Duplicate source-event review")
            identities.add(identity)
            reviews.append(dict(record_id=record_id, event=rule["event"],
                decision_id=rule["decision_id"], status=rule["status"],
                evidence_locator=decision["evidence_locator"]))
    return reviews
