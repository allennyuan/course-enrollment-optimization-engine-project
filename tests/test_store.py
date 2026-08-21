"""Phase 1 ballot box."""

import pytest

from ceoe.milp_solver import Student
from ceoe.store import PreferenceStore


@pytest.fixture
def store(tmp_path):
    return PreferenceStore(tmp_path / "prefs.db")


def test_submit_then_load_roundtrips(store):
    store.submit("S1", "MAnalytics", ["A", "B"], completed=["P1"], is_graduating=True)

    students = store.load_students()

    assert len(students) == 1
    assert students[0] == Student(
        sid="S1", program="MAnalytics", is_graduating=True,
        completed=frozenset({"P1"}), ranking=("A", "B"),
    )


def test_ranking_order_is_preserved(store):
    store.submit("S1", "MEng", ["C", "A", "B"])
    assert store.load_students()[0].ranking == ("C", "A", "B")


def test_resubmission_supersedes_the_earlier_ballot(store):
    store.submit("S1", "MEng", ["A"])
    store.submit("S1", "MEng", ["B", "C"])

    students = store.load_students()

    assert len(students) == 1
    assert students[0].ranking == ("B", "C")


def test_duplicate_course_is_rejected(store):
    with pytest.raises(ValueError, match="ranked twice"):
        store.submit("S1", "MEng", ["A", "A"])


def test_blank_student_id_is_rejected(store):
    with pytest.raises(ValueError, match="Student ID"):
        store.submit("  ", "MEng", ["A"])


def test_terms_are_isolated(store):
    store.submit("S1", "MEng", ["A"], term_year=2025)
    store.submit("S1", "MEng", ["B"], term_year=2026)

    assert store.load_students(term_year=2025)[0].ranking == ("A",)
    assert store.load_students(term_year=2026)[0].ranking == ("B",)
    assert store.count(term_year=2026) == 1


def test_clear_is_scoped_to_a_term(store):
    store.submit("S1", "MEng", ["A"], term_year=2025)
    store.submit("S2", "MEng", ["B"], term_year=2026)

    store.clear(term_year=2025)

    assert store.count(term_year=2025) == 0
    assert store.count(term_year=2026) == 1


def test_seed_bulk_loads_a_cohort(store):
    cohort = [Student(f"S{i}", ranking=("A",)) for i in range(5)]
    assert store.seed(cohort) == 5
    assert store.count() == 5
