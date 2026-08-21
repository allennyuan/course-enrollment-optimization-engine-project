"""Section VI callbacks, exercised as plain functions.

Dash callbacks are ordinary Python underneath the decorator, so they can be
called directly. This covers the elicitation logic that the solver tests cannot
see: prerequisite filtering, duplicate suppression, and the guarantee that the
student write path never touches the optimiser.
"""

import pytest

from ceoe import app as ceoe_app
from ceoe.app import (
    filter_rank_options,
    live_feedback,
    run_milp,
    save_preferences,
)
from ceoe.store import PreferenceStore

NO_PICKS = (None, None, None, None, None)
ALL_PREREQS = ["INDENG 221", "INDENG 222", "INDENG 240", "INDENG 241", "INDENG 242A"]


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    store = PreferenceStore(tmp_path / "callbacks.db")
    monkeypatch.setattr(ceoe_app, "store", store)
    return store


def option_values(options):
    return [option["value"] for option in options]


# ---- prerequisite filtering at elicitation time ---------------------------
def test_empty_transcript_offers_only_unrestricted_courses():
    rank1, *_ = filter_rank_options(*NO_PICKS, [])

    values = option_values(rank1)
    assert "INDENG 231" in values          # no prerequisites
    assert "INDENG 230" not in values      # needs INDENG 240 + 241
    assert "INDENG 242B" not in values     # needs INDENG 242A


def test_transcript_unlocks_gated_courses():
    rank1, *_ = filter_rank_options(*NO_PICKS, ALL_PREREQS)

    values = option_values(rank1)
    assert {"INDENG 230", "INDENG 242B", "INDENG 223"} <= set(values)


def test_partial_transcript_does_not_unlock_conjunctive_prereqs():
    rank1, *_ = filter_rank_options(*NO_PICKS, ["INDENG 240"])
    assert "INDENG 230" not in option_values(rank1)


def test_already_ranked_course_is_removed_from_other_ranks():
    picks = ("INDENG 231", None, None, None, None)
    rank1, rank2, *_ = filter_rank_options(*picks, [])

    assert "INDENG 231" in option_values(rank1)      # stays on its own dropdown
    assert "INDENG 231" not in option_values(rank2)  # cannot be ranked twice


def test_option_labels_carry_units_and_meeting_time():
    rank1, *_ = filter_rank_options(*NO_PICKS, [])
    label = next(o["label"] for o in rank1 if o["value"] == "INDENG 231")
    assert "3u" in label and "Mo, We" in label


# ---- live feedback --------------------------------------------------------
def test_feedback_reports_eligibility_before_any_pick():
    alert = live_feedback(*NO_PICKS, [])
    assert "electives are open to you" in str(alert.children)


def test_feedback_warns_when_the_unit_budget_binds():
    """Three 3-unit picks fit in 9u; the message should say so."""
    picks = ("INDENG 231", "INDENG 256", "INDENG C253", None, None)
    rendered = str(live_feedback(*picks, []))
    assert "At most 3" in rendered


def test_feedback_flags_a_schedule_conflict():
    """2025 is the term with genuine overlaps in the source data."""
    from ceoe.data_loader import load_catalog

    catalog = load_catalog(2025)
    first, second = catalog.conflicts[0]
    original = ceoe_app.DEFAULT_YEAR
    ceoe_app.DEFAULT_YEAR = 2025
    try:
        rendered = str(live_feedback(first, second, None, None, None, ALL_PREREQS))
    finally:
        ceoe_app.DEFAULT_YEAR = original

    assert "Schedule conflict" in rendered


# ---- the student write path ----------------------------------------------
def test_submission_persists_one_ballot(isolated_store):
    result = save_preferences(1, "S1", "MAnalytics", True, ["INDENG 221"],
                              "INDENG 231", "INDENG 256", None, None, None)

    assert "Preferences recorded" in str(result.children)
    students = isolated_store.load_students(term_year=ceoe_app.DEFAULT_YEAR)
    assert len(students) == 1
    assert students[0].ranking == ("INDENG 231", "INDENG 256")
    assert students[0].is_graduating is True


def test_submission_requires_a_student_id(isolated_store):
    result = save_preferences(1, "  ", "MEng", False, [], "INDENG 231", None, None, None, None)
    assert result.color == "danger"
    assert isolated_store.count(term_year=ceoe_app.DEFAULT_YEAR) == 0


def test_submission_requires_at_least_one_ranked_course(isolated_store):
    result = save_preferences(1, "S1", "MEng", False, [], None, None, None, None, None)
    assert result.color == "danger"
    assert isolated_store.count(term_year=ceoe_app.DEFAULT_YEAR) == 0


def test_student_path_never_invokes_the_solver(isolated_store, monkeypatch):
    """Section VI's concurrency claim depends on this staying true."""
    def explode(*args, **kwargs):
        raise AssertionError("solve_enrollment must not run during elicitation")

    monkeypatch.setattr(ceoe_app, "solve_enrollment", explode)

    save_preferences(1, "S1", "MEng", False, [], "INDENG 231", None, None, None, None)
    filter_rank_options(*NO_PICKS, [])
    live_feedback("INDENG 231", None, None, None, None, [])


# ---- the admin path -------------------------------------------------------
def test_admin_run_reports_when_no_ballots_exist(isolated_store):
    children, data = run_milp(1, ceoe_app.DEFAULT_YEAR, 12, 3, 1.5, "reserved",
                              ["capacity", "units", "conflicts", "minload", "core"])
    assert data is None
    assert "No ballots on file" in str(children.children)


def test_admin_run_solves_and_returns_rows(isolated_store):
    from ceoe.cohort import generate_cohort
    from ceoe.data_loader import load_catalog

    catalog = load_catalog(ceoe_app.DEFAULT_YEAR)
    isolated_store.seed(generate_cohort(catalog)[:40], term_year=ceoe_app.DEFAULT_YEAR)

    _children, payload = run_milp(1, ceoe_app.DEFAULT_YEAR, 12, 3, 1.5, "reserved",
                                  ["capacity", "units", "conflicts", "minload", "core"])

    rows = payload["rows"]
    assert payload["year"] == ceoe_app.DEFAULT_YEAR
    assert rows and len(rows) == 40
    assert {"Student", "Assigned", "Units", "Ranks received"} <= set(rows[0])


def test_status_card_reports_gap_not_bare_optimal(isolated_store):
    """A gap-tolerant solve must not claim a bare, provably-'Optimal' result."""
    from ceoe.cohort import generate_cohort
    from ceoe.data_loader import load_catalog

    catalog = load_catalog(ceoe_app.DEFAULT_YEAR)
    isolated_store.seed(generate_cohort(catalog)[:30], term_year=ceoe_app.DEFAULT_YEAR)

    children, _ = run_milp(1, ceoe_app.DEFAULT_YEAR, 12, 3, 1.5, "reserved",
                           ["capacity", "units", "conflicts", "minload", "core"])

    rendered = str(children)
    assert "Near-optimal" in rendered
    assert "within 0.5% of optimum" in rendered
