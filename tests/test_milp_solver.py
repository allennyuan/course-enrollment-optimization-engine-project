"""Section V solver: one test per constraint in the Section IV formulation."""

import pytest

from ceoe.cohort import generate_cohort
from ceoe.data_loader import Catalog, Course, load_catalog
from ceoe.milp_solver import (
    SolverConfig,
    Student,
    max_courses_under_budget,
    solve_enrollment,
)
from ceoe.schedule import parse_meeting_pattern


def make_course(code, units=3, capacity=100, reserved=0, prereqs=(),
                slot="Mo 09:00 am - 09:59 am", elective=True):
    return Course(
        code=code, units=units, is_elective=elective, prereqs=tuple(prereqs),
        instructor=None, pattern=parse_meeting_pattern(slot), raw_time_slot=slot,
        capacity=capacity, reserved_manalytics=reserved,
        peak_enrolled=None, final_enrolled=None, drop_rate=None,
    )


def make_catalog(*courses, year=2026):
    return Catalog(year=year, semester="Spring",
                   courses={course.code: course for course in courses})


# Distinct, non-overlapping slots so tests only exercise the constraint they name.
SLOTS = [
    "Mo 09:00 am - 09:59 am", "Mo 10:00 am - 10:59 am", "Mo 11:00 am - 11:59 am",
    "Mo 01:00 pm - 01:59 pm", "Mo 02:00 pm - 02:59 pm", "Mo 03:00 pm - 03:59 pm",
]


# --------------------------------------------------------------------------
# Eq 2 — capacity
# --------------------------------------------------------------------------
def test_capacity_is_never_exceeded():
    catalog = make_catalog(make_course("A", capacity=2, slot=SLOTS[0]))
    students = [Student(f"S{i}", ranking=("A",)) for i in range(10)]

    solution = solve_enrollment(students, catalog, SolverConfig(min_courses=0))

    assert solution.is_optimal
    assert sum(len(courses) for courses in solution.assignments.values()) == 2


def test_zero_capacity_course_is_not_offered():
    """Capacity <= 0 means the section was cancelled, not 'unlimited'."""
    catalog = make_catalog(make_course("A", capacity=0, slot=SLOTS[0]))
    assert catalog.electives == []


# --------------------------------------------------------------------------
# Eq 3 — unit cap
# --------------------------------------------------------------------------
def test_unit_cap_is_respected():
    catalog = make_catalog(*[make_course(c, units=4, slot=s) for c, s in zip("ABC", SLOTS)])
    student = Student("S1", ranking=("A", "B", "C"))

    solution = solve_enrollment([student], catalog, SolverConfig(max_units=9, min_courses=0))

    assert solution.students[0].units <= 9
    assert len(solution.assignments["S1"]) == 2   # 4+4=8 fits, 4+4+4=12 does not


def test_core_courses_consume_the_unit_budget():
    """A mandatory 3-unit core leaves 9 of 12 units for electives."""
    catalog = make_catalog(
        make_course("CORE", units=3, elective=False, slot="Fr 08:00 am - 08:59 am"),
        *[make_course(c, units=3, slot=s) for c, s in zip("ABCD", SLOTS)],
    )
    student = Student("S1", ranking=("A", "B", "C", "D"))

    with_core = solve_enrollment([student], catalog, SolverConfig(min_courses=0))
    without = solve_enrollment(
        [student], catalog, SolverConfig(min_courses=0, enforce_core_load=False)
    )

    assert len(with_core.assignments["S1"]) == 3    # 9 units of electives
    assert len(without.assignments["S1"]) == 4      # full 12 units


# --------------------------------------------------------------------------
# Eq 4 — time conflicts
# --------------------------------------------------------------------------
def test_conflicting_courses_are_never_both_assigned():
    catalog = make_catalog(
        make_course("A", slot="Mo, We 10:00 am - 11:29 am"),
        make_course("B", slot="Mo, We 11:00 am - 11:59 am"),
    )
    student = Student("S1", ranking=("A", "B"))

    solution = solve_enrollment([student], catalog, SolverConfig(min_courses=0))

    assert catalog.conflicts == [("A", "B")]
    assert len(solution.assignments["S1"]) == 1


def test_courses_colliding_with_core_are_ineligible():
    catalog = make_catalog(
        make_course("CORE", elective=False, slot="Tu 10:00 am - 11:29 am"),
        make_course("A", slot="Tu 11:00 am - 11:59 am"),
        make_course("B", slot="Tu 01:00 pm - 01:59 pm"),
    )
    student = Student("S1", ranking=("A", "B"))

    solution = solve_enrollment([student], catalog, SolverConfig(min_courses=0))

    assert solution.assignments["S1"] == ["B"]


# --------------------------------------------------------------------------
# Eq 6 — prerequisites
# --------------------------------------------------------------------------
def test_prerequisites_block_assignment():
    catalog = make_catalog(make_course("ADV", prereqs=("BASIC",), slot=SLOTS[0]))
    unqualified = Student("S1", ranking=("ADV",))
    qualified = Student("S2", ranking=("ADV",), completed=frozenset({"BASIC"}))

    solution = solve_enrollment([unqualified, qualified], catalog, SolverConfig(min_courses=0))

    assert solution.assignments["S1"] == []
    assert solution.assignments["S2"] == ["ADV"]


def test_all_conjunctive_prerequisites_are_required():
    catalog = make_catalog(make_course("ADV", prereqs=("P1", "P2"), slot=SLOTS[0]))
    partial = Student("S1", ranking=("ADV",), completed=frozenset({"P1"}))

    solution = solve_enrollment([partial], catalog, SolverConfig(min_courses=0))

    assert solution.assignments["S1"] == []


# --------------------------------------------------------------------------
# Eq 7 — corequisite bundling
# --------------------------------------------------------------------------
def test_corequisites_are_taken_together_or_not_at_all():
    catalog = make_catalog(
        make_course("LEC", slot=SLOTS[0]), make_course("LAB", slot=SLOTS[1]),
    )
    student = Student("S1", ranking=("LEC", "LAB"))

    solution = solve_enrollment(
        [student], catalog, SolverConfig(min_courses=0), corequisites=[("LEC", "LAB")]
    )

    assigned = set(solution.assignments["S1"])
    assert assigned in ({"LEC", "LAB"}, set())


def test_unreachable_lab_blocks_its_lecture():
    """If the lab is full, the lecture must not be assigned alone."""
    catalog = make_catalog(
        make_course("LEC", capacity=10, slot=SLOTS[0]),
        make_course("LAB", capacity=1, slot=SLOTS[1]),
    )
    students = [Student(f"S{i}", ranking=("LEC", "LAB")) for i in range(5)]

    solution = solve_enrollment(
        students, catalog, SolverConfig(min_courses=0), corequisites=[("LEC", "LAB")]
    )

    for assigned in solution.assignments.values():
        assert ("LEC" in assigned) == ("LAB" in assigned)


def test_lecture_is_dropped_when_the_lab_is_not_offered():
    catalog = make_catalog(make_course("LEC", slot=SLOTS[0]))
    student = Student("S1", ranking=("LEC",))

    solution = solve_enrollment(
        [student], catalog, SolverConfig(min_courses=0), corequisites=[("LEC", "LAB")]
    )

    assert solution.assignments["S1"] == []


# --------------------------------------------------------------------------
# Eq 8 — major quotas
# --------------------------------------------------------------------------
def test_reserved_seats_cap_non_manalytics_enrollment():
    catalog = make_catalog(make_course("A", capacity=10, reserved=4, slot=SLOTS[0]))
    others = [Student(f"E{i}", program="MEng", ranking=("A",)) for i in range(20)]

    solution = solve_enrollment(others, catalog, SolverConfig(min_courses=0))

    assert sum(len(c) for c in solution.assignments.values()) == 6   # 10 - 4 held back


def test_reserved_seats_are_released_to_manalytics_students():
    catalog = make_catalog(make_course("A", capacity=10, reserved=4, slot=SLOTS[0]))
    cohort = (
        [Student(f"E{i}", program="MEng", ranking=("A",)) for i in range(20)]
        + [Student(f"M{i}", program="MAnalytics", ranking=("A",)) for i in range(4)]
    )

    solution = solve_enrollment(cohort, catalog, SolverConfig(min_courses=0))

    course = solution.courses[0]
    assert course.assigned == 10
    assert course.manalytics_assigned == 4


def test_hard_min_quota_mode_reports_shortfall_instead_of_infeasibility():
    """The literal Eq 8 with too few MAnalytics bidders must stay solvable."""
    catalog = make_catalog(make_course("A", capacity=10, reserved=5, slot=SLOTS[0]))
    cohort = [Student("M1", program="MAnalytics", ranking=("A",))]

    solution = solve_enrollment(
        cohort, catalog, SolverConfig(min_courses=0, quota_mode="hard_min")
    )

    assert solution.is_optimal
    assert solution.quota_shortfalls == {"A": 4}


def test_quota_mode_off_ignores_reservations():
    catalog = make_catalog(make_course("A", capacity=10, reserved=8, slot=SLOTS[0]))
    others = [Student(f"E{i}", program="MEng", ranking=("A",)) for i in range(20)]

    solution = solve_enrollment(others, catalog, SolverConfig(min_courses=0, quota_mode="off"))

    assert sum(len(c) for c in solution.assignments.values()) == 10


# --------------------------------------------------------------------------
# Eq 1 — objective, seniority, strategy-proofness
# --------------------------------------------------------------------------
def test_higher_ranked_course_wins_the_scarce_seat():
    catalog = make_catalog(
        make_course("TOP", capacity=1, slot=SLOTS[0]),
        make_course("SAFE", capacity=5, slot=SLOTS[1]),
    )
    student = Student("S1", ranking=("TOP", "SAFE"))

    solution = solve_enrollment([student], catalog, SolverConfig(min_courses=1, max_units=3))

    assert solution.assignments["S1"] == ["TOP"]


def test_graduating_student_outranks_a_peer_for_the_last_seat():
    catalog = make_catalog(make_course("A", capacity=1, slot=SLOTS[0]))
    senior = Student("SENIOR", ranking=("A",), is_graduating=True)
    junior = Student("JUNIOR", ranking=("A",), is_graduating=False)

    solution = solve_enrollment([senior, junior], catalog, SolverConfig(min_courses=0))

    assert solution.assignments["SENIOR"] == ["A"]
    assert solution.assignments["JUNIOR"] == []


def test_seniority_multiplier_of_one_removes_the_advantage():
    catalog = make_catalog(make_course("A", capacity=1, slot=SLOTS[0]))
    cohort = [Student("SENIOR", ranking=("A",), is_graduating=True),
              Student("JUNIOR", ranking=("A",))]

    solution = solve_enrollment(
        cohort, catalog, SolverConfig(min_courses=0, senior_multiplier=1.0)
    )

    assert sum(len(c) for c in solution.assignments.values()) == 1   # a tie, either wins


def test_unranked_courses_are_not_assigned_by_default():
    """Strategy-proofness relies on students only receiving what they bid on."""
    catalog = make_catalog(make_course("A", slot=SLOTS[0]), make_course("B", slot=SLOTS[1]))
    student = Student("S1", ranking=("A",))

    solution = solve_enrollment([student], catalog, SolverConfig(min_courses=2))

    assert solution.assignments["S1"] == ["A"]


def test_allow_unranked_lets_the_solver_fill_the_floor():
    catalog = make_catalog(make_course("A", slot=SLOTS[0]), make_course("B", slot=SLOTS[1]))
    student = Student("S1", ranking=("A",))

    solution = solve_enrollment(
        [student], catalog, SolverConfig(min_courses=2, allow_unranked=True)
    )

    assert set(solution.assignments["S1"]) == {"A", "B"}


# --------------------------------------------------------------------------
# Eq 5 — minimum load and the achievability cap
# --------------------------------------------------------------------------
@pytest.mark.parametrize("units, budget, expected", [
    ([3, 3, 3, 3], 9, 3),
    ([4, 3, 3, 3], 9, 3),     # cheapest-first: 3+3+3
    ([4, 4, 4], 9, 2),
    ([4], 3, 0),
    ([], 9, 0),
    ([3, 3], 0, 0),
])
def test_max_courses_under_budget(units, budget, expected):
    codes = [f"C{i}" for i in range(len(units))]
    unit_map = dict(zip(codes, units))
    assert max_courses_under_budget(codes, unit_map, budget) == expected


def test_impossible_floor_is_lowered_not_penalised():
    """A student whose only options are 4-unit courses cannot hold three of them."""
    catalog = make_catalog(*[make_course(c, units=4, slot=s) for c, s in zip("ABC", SLOTS)])
    student = Student("S1", ranking=("A", "B", "C"))

    solution = solve_enrollment([student], catalog, SolverConfig(max_units=9, min_courses=3))

    assert solution.unreachable_floor == {"S1": 2}
    assert solution.load_shortfalls == {}          # not the student's fault, not a shortfall
    assert len(solution.assignments["S1"]) == 2


def test_genuine_capacity_shortfall_is_still_reported():
    catalog = make_catalog(
        make_course("A", capacity=1, slot=SLOTS[0]), make_course("B", capacity=1, slot=SLOTS[1])
    )
    cohort = [Student(f"S{i}", ranking=("A", "B")) for i in range(3)]

    solution = solve_enrollment(cohort, catalog, SolverConfig(min_courses=2))

    assert solution.is_optimal
    assert sum(solution.load_shortfalls.values()) > 0


# --------------------------------------------------------------------------
# Degenerate inputs
# --------------------------------------------------------------------------
def test_empty_cohort_solves_trivially():
    catalog = make_catalog(make_course("A", slot=SLOTS[0]))
    solution = solve_enrollment([], catalog, SolverConfig())
    assert solution.assignments == {}


def test_catalog_with_no_electives_is_reported_not_crashed():
    catalog = make_catalog(make_course("CORE", elective=False, slot=SLOTS[0]))
    solution = solve_enrollment([Student("S1")], catalog, SolverConfig())
    assert solution.assignments == {"S1": []}
    assert any("No biddable electives" in w for w in solution.warnings)


def test_student_with_no_ranking_is_left_unassigned():
    catalog = make_catalog(make_course("A", slot=SLOTS[0]))
    solution = solve_enrollment([Student("S1", ranking=())], catalog, SolverConfig())
    assert solution.assignments["S1"] == []


def test_invalid_quota_mode_is_rejected():
    with pytest.raises(ValueError, match="quota_mode"):
        SolverConfig(quota_mode="nonsense")


# --------------------------------------------------------------------------
# Full-cohort invariants against the real 2026 catalog
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def solved_2026():
    catalog = load_catalog(2026)
    cohort = generate_cohort(catalog)
    return catalog, cohort, solve_enrollment(cohort, catalog, SolverConfig())


def test_full_cohort_solves_to_optimality_quickly(solved_2026):
    _, _, solution = solved_2026
    assert solution.is_optimal
    assert solution.solve_seconds < 30, "250-student instance should close in seconds"


def test_no_student_exceeds_the_unit_cap(solved_2026):
    catalog, _, solution = solved_2026
    core_units = sum(catalog.units[c] for c in catalog.core)
    for outcome in solution.students:
        assert outcome.units + core_units <= 12


def test_no_course_is_oversubscribed(solved_2026):
    catalog, _, solution = solved_2026
    for course in solution.courses:
        assert course.assigned <= catalog.capacities[course.code]


def test_reservations_hold_across_the_cohort(solved_2026):
    catalog, _, solution = solved_2026
    for course in solution.courses:
        reserved = catalog.quotas.get(course.code, 0)
        non_manalytics = course.assigned - course.manalytics_assigned
        assert non_manalytics <= catalog.capacities[course.code] - reserved


def test_every_assignment_was_actually_ranked(solved_2026):
    _, cohort, solution = solved_2026
    by_sid = {student.sid: student for student in cohort}
    for sid, assigned in solution.assignments.items():
        assert set(assigned) <= set(by_sid[sid].ranking)


def test_every_assignment_satisfies_its_prerequisites(solved_2026):
    catalog, cohort, solution = solved_2026
    by_sid = {student.sid: student for student in cohort}
    for sid, assigned in solution.assignments.items():
        completed = set(by_sid[sid].completed)
        for course in assigned:
            assert set(catalog.courses[course].prereqs) <= completed


# --------------------------------------------------------------------------
# Fairness objective — the equity/efficiency trade-off
# --------------------------------------------------------------------------
def test_utilitarian_objective_is_blind_to_distribution():
    """The reviewer's scenario: (200,100) and (150,150) score identically.

    Two students, four courses, each worth the same to whoever holds it. A pure
    sum-maximising objective cannot distinguish the lopsided split from the even
    one — both total 4 courses' worth of welfare.
    """
    catalog = make_catalog(*[make_course(c, capacity=1, slot=s) for c, s in zip("ABCD", SLOTS)])
    greedy = Student("GREEDY", ranking=("A", "B", "C", "D"))
    modest = Student("MODEST", ranking=("A", "B", "C", "D"))

    solution = solve_enrollment([greedy, modest], catalog,
                                SolverConfig(min_courses=0, max_units=12))

    # All four seats are handed out; the sum is fixed regardless of who gets what.
    assert sum(len(a) for a in solution.assignments.values()) == 4


def test_fairness_weight_raises_the_worst_off_student():
    """Maximin must not leave one student at zero while another is saturated."""
    catalog = make_catalog(
        make_course("HOT", capacity=1, slot=SLOTS[0]),
        make_course("ALSO", capacity=1, slot=SLOTS[1]),
    )
    # Both rank HOT first; only one can have it.
    first = Student("S1", ranking=("HOT", "ALSO"))
    second = Student("S2", ranking=("HOT", "ALSO"))

    fair = solve_enrollment([first, second], catalog,
                            SolverConfig(min_courses=0, fairness_weight=0.8))

    # Nobody is shut out entirely — each gets one of the two courses.
    assert all(len(a) == 1 for a in fair.assignments.values())
    assert fair.equity()["min"] > 0


def test_satisfaction_is_normalised_per_student():
    """A student who ranked fewer courses is not automatically 'worse off'.

    S_SMALL can only ever reach one course; S_BIG can reach two. Both being
    fully served should read as satisfaction 1.0 for each, not 0.5 for S_SMALL.
    """
    catalog = make_catalog(
        make_course("A", capacity=5, slot=SLOTS[0]),
        make_course("B", capacity=5, slot=SLOTS[1]),
    )
    small = Student("S_SMALL", ranking=("A",))
    big = Student("S_BIG", ranking=("A", "B"))

    solution = solve_enrollment([small, big], catalog, SolverConfig(min_courses=0))

    assert solution.satisfaction["S_SMALL"] == pytest.approx(1.0)
    assert solution.satisfaction["S_BIG"] == pytest.approx(1.0)


def test_fairness_weight_zero_reproduces_the_utilitarian_optimum():
    """Backward compatibility: the default must be the original model."""
    catalog = make_catalog(*[make_course(c, capacity=2, slot=s) for c, s in zip("ABC", SLOTS)])
    cohort = [Student(f"S{i}", ranking=("A", "B", "C")) for i in range(4)]

    plain = solve_enrollment(cohort, catalog, SolverConfig(min_courses=0))
    explicit = solve_enrollment(cohort, catalog,
                                SolverConfig(min_courses=0, fairness_weight=0.0))

    assert plain.objective == pytest.approx(explicit.objective)


def test_fairness_weight_is_validated():
    with pytest.raises(ValueError, match="fairness_weight"):
        SolverConfig(fairness_weight=1.5)
    with pytest.raises(ValueError, match="fairness_weight"):
        SolverConfig(fairness_weight=-0.1)


def test_equity_reports_gini_and_floor():
    catalog = make_catalog(*[make_course(c, capacity=3, slot=s) for c, s in zip("ABC", SLOTS)])
    cohort = [Student(f"S{i}", ranking=("A", "B", "C")) for i in range(6)]

    equity = solve_enrollment(cohort, catalog, SolverConfig(min_courses=0)).equity()

    assert {"min", "median", "mean", "gini", "pct_below_half"} <= set(equity)
    assert 0.0 <= equity["gini"] <= 1.0


# --------------------------------------------------------------------------
# Sprint 3 — ML virtual capacity (Section VIII integration)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seats, melt, cap, expected", [
    (100, 0.00, 0.30, 100),     # no prediction -> unchanged
    (100, 0.20, 0.30, 125),     # 100 / 0.8
    (100, 0.50, 0.30, 142),     # clamped to 0.30 -> 100 / 0.7
    (100, -0.1, 0.30, 100),     # negative melt ignored
    (None, 0.20, 0.30, None),   # uncapped section stays uncapped
])
def test_virtual_capacity(seats, melt, cap, expected):
    from ceoe.milp_solver import virtual_capacity
    assert virtual_capacity(seats, melt, cap) == expected


def test_melt_prediction_admits_more_students():
    catalog = make_catalog(make_course("A", capacity=10, slot=SLOTS[0]))
    cohort = [Student(f"S{i}", ranking=("A",)) for i in range(30)]

    plain = solve_enrollment(cohort, catalog, SolverConfig(min_courses=0))
    inflated = solve_enrollment(cohort, catalog, SolverConfig(min_courses=0),
                                melt_rates={"A": 0.20})

    assert plain.courses[0].assigned == 10
    assert inflated.courses[0].assigned == 12      # floor(10 / 0.8)


def test_melt_inflation_is_capped():
    """A runaway prediction must not blow the room wide open."""
    catalog = make_catalog(make_course("A", capacity=10, slot=SLOTS[0]))
    cohort = [Student(f"S{i}", ranking=("A",)) for i in range(50)]

    solution = solve_enrollment(cohort, catalog,
                                SolverConfig(min_courses=0, max_melt_rate=0.30),
                                melt_rates={"A": 0.95})

    assert solution.courses[0].assigned == 14      # floor(10 / 0.7), not 200


def test_no_melt_rates_reproduces_raw_capacity():
    catalog = make_catalog(make_course("A", capacity=5, slot=SLOTS[0]))
    cohort = [Student(f"S{i}", ranking=("A",)) for i in range(20)]

    assert solve_enrollment(cohort, catalog, SolverConfig(min_courses=0)) \
        .courses[0].assigned == 5


def test_max_melt_rate_is_validated():
    with pytest.raises(ValueError, match="max_melt_rate"):
        SolverConfig(max_melt_rate=1.0)
