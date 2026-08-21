"""Catalog ingestion against the real workbook."""

import pytest

from ceoe.data_loader import load_catalog, load_frame


def test_loads_latest_term_by_default():
    assert load_catalog().year == 2026


def test_course_codes_are_normalised():
    """Source codes carry non-breaking spaces ("INDENG\xa0290\xa0#01")."""
    catalog = load_catalog(2026)
    assert "INDENG 290 #03" in catalog.electives
    assert not any("\xa0" in code for code in catalog.courses)


def test_unscheduled_offerings_are_excluded_not_assigned():
    """INDENG 290 #01 and #04 have blank Time_Slots in 2026 — they were not taught."""
    catalog = load_catalog(2026)
    assert "INDENG 290 #01" not in catalog.electives
    assert "INDENG 290 #01" in catalog.skipped


def test_core_and_electives_are_separated():
    catalog = load_catalog(2026)
    assert catalog.core == ["INDENG 243"]          # Is_Elective is False
    assert "INDENG 243" not in catalog.electives


def test_conjunctive_prerequisites_are_split():
    catalog = load_catalog(2026)
    assert catalog.prereqs["INDENG 230"] == ("INDENG 240", "INDENG 241")
    assert catalog.prereqs["INDENG 222"] == ("INDENG 221",)


def test_eligibility_requires_every_prerequisite():
    catalog = load_catalog(2026)
    assert "INDENG 230" not in catalog.eligible_courses({"INDENG 240"})
    assert "INDENG 230" in catalog.eligible_courses({"INDENG 240", "INDENG 241"})


def test_courses_without_prerequisites_are_always_eligible():
    catalog = load_catalog(2026)
    assert "INDENG 231" in catalog.eligible_courses(set())


def test_quotas_only_include_real_reservations():
    catalog = load_catalog(2026)
    assert catalog.quotas["INDENG 230"] == 66
    assert "INDENG C253" not in catalog.quotas   # Reserved_MAnalytics is 0


def test_2025_conflicts_are_detected_from_time_slots():
    catalog = load_catalog(2025)
    assert ("INDENG 242B", "INDENG 290 #05") in catalog.conflicts
    assert ("INDENG 290 #02", "INDENG 290 #03") in catalog.conflicts


def test_2026_schedule_is_conflict_free():
    """The 2026 registrar staggered every elective; Eq 4 is vacuous that term."""
    assert load_catalog(2026).conflicts == []


def test_unknown_term_raises():
    with pytest.raises(ValueError, match="Available years"):
        load_catalog(1999)
    with pytest.raises(ValueError, match="Available"):
        load_catalog(2026, semester="Fall")


def test_required_columns_are_validated(tmp_path):
    import pandas as pd
    bad = tmp_path / "bad.xlsx"
    pd.DataFrame({"Year": [2026], "Course_Code": ["X"]}).to_excel(bad, index=False)
    with pytest.raises(ValueError, match="missing expected column"):
        load_frame(bad)
