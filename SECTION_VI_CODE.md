## VI. Python Backend Core Implementation (via PuLP)

To validate our mathematical formulation, we constructed a functional prototype of the core optimization engine using the open-source Python library PuLP, solved by the bundled CBC branch-and-cut engine.

Two additions since the previous revision are marked inline: the **satisfaction floor** (Eq 9) that makes the objective equity-aware, and the **virtual capacity** substitution in Eq 2 that consumes the ML melt predictions from Section VIII.

```python
import pulp
from typing import Any, Dict, List, Sequence, Tuple


def best_achievable_utility(student, eligible, units, conflicts, budget, rank_points) -> float:
    """Compute h_i — the utility student i would receive with no competition.

    This is the denominator that makes cross-student fairness comparisons
    meaningful. Raw utilities are not comparable: a student who ranked five
    courses can reach 300 points while one who ranked two tops out at 180, so an
    un-normalised floor would be permanently pinned by the second student and
    would buy no real fairness.

    Exact by enumeration — students rank at most five courses, so there are at
    most 2^5 = 32 bundles to test against the unit budget and conflict set.
    """
    ranked = [c for c in eligible if c in student.ranking]
    conflict_set = {frozenset(pair) for pair in conflicts}
    best = 0.0
    for mask in range(1 << len(ranked)):
        bundle = [ranked[b] for b in range(len(ranked)) if mask & (1 << b)]
        if sum(units.get(c, 0) for c in bundle) > budget:
            continue
        if any(frozenset((a, b)) in conflict_set
               for n, a in enumerate(bundle) for b in bundle[n + 1:]):
            continue
        best = max(best, sum(student.utility(c, rank_points) for c in bundle))
    return best


def virtual_capacity(seats, melt_rate, cap) -> int:
    """Inflate raw seats into the capacity the solver should actually fill.

    Section VIII predicts a melt rate d_j — the fraction of assigned students
    expected to drop before census. Filling to exactly s_j therefore leaves a
    course under-enrolled at census (historical mean melt is 15%, reaching 59%
    on individual offerings). The controlled-overbooking bound is

        v_j = floor(s_j / (1 - d_j))

    `cap` bounds d_j so one noisy prediction cannot dramatically overbook a room.
    """
    melt = min(max(melt_rate, 0.0), cap)
    return seats if melt <= 0 else max(seats, int(seats / (1.0 - melt)))


def solve_enrollment(students, catalog, config=None, corequisites=(),
                     melt_rates=None) -> Dict[str, Any]:
    """Execute global course enrollment optimization via MILP.

    Translates administrative policy and student ordinal preferences into a
    PuLP decision model, then solves it with CBC. `melt_rates` carries the
    Section VIII predictions; omitting it reduces Eq 2 to raw seat counts.
    """
    model = pulp.LpProblem("Advanced_IEOR_Enrollment_Optimization", pulp.LpMaximize)

    eligible: Dict[str, List[str]] = {}
    x: Dict[Tuple[str, str], pulp.LpVariable] = {}
    load_slack: Dict[str, pulp.LpVariable] = {}
    quota_slack: Dict[str, pulp.LpVariable] = {}

    # Decision variables. Eq 6 (prerequisites) is enforced structurally: an
    # ineligible (student, course) column is never created, so the feasible
    # region is identical to forced-zeroing but the model is far smaller.
    for student in students:
        allowed = catalog.eligible_courses(student.completed_courses)
        eligible[student.sid] = allowed
        load_slack[student.sid] = pulp.LpVariable(f"slack_load_{student.sid}", lowBound=0)
        for course in allowed:
            x[student.sid, course] = pulp.LpVariable(
                f"assign_{student.sid}_{course}", cat=pulp.LpBinary
            )
    for course in catalog.electives:
        quota_slack[course] = pulp.LpVariable(f"slack_quota_{course}", lowBound=0)

    # Eq 1 — Utilitarian term: weighted social welfare
    welfare = pulp.lpSum(
        (config.senior_multiplier if student.is_graduating else 1.0)
        * student.utility(course, config.rank_points)
        * x[student.sid, course]
        for student in students
        for course in eligible[student.sid]
    )

    # Eq 9 — NEW: Rawlsian satisfaction floor (egalitarian term).
    # The utilitarian objective alone is indifferent between (200, 100) and
    # (150, 150). min() is nonlinear, but bounding one auxiliary variable below
    # every student's satisfaction ratio and rewarding it is exactly equivalent
    # and linear — the solver raises the floor to min_i r_i on its own.
    ceilings: Dict[str, float] = {}
    floor_var = None
    if config.fairness_weight > 0:
        for student in students:
            ceilings[student.sid] = best_achievable_utility(
                student, eligible[student.sid], catalog.units,
                catalog.conflicts, config.max_units, config.rank_points,
            )
        floor_var = pulp.LpVariable("satisfaction_floor", lowBound=0, upBound=1)
        for student in students:
            if ceilings[student.sid] <= 0:
                continue    # no achievable satisfaction; would peg the floor at 0
            model += (
                floor_var * ceilings[student.sid]
                <= pulp.lpSum(
                    student.utility(course, config.rank_points) * x[student.sid, course]
                    for course in eligible[student.sid]
                ),
                f"Satisfaction_Floor_{student.sid}"
            )

    # Blended objective (Eq 1'): a = 0 is purely utilitarian, a = 1 purely
    # egalitarian. N rescales the floor onto the welfare scale so that `a` reads
    # as a true 0-1 blend and the slack penalties keep their calibrated meaning.
    normaliser = sum(
        (config.senior_multiplier if s.is_graduating else 1.0) * ceilings.get(s.sid, 0.0)
        for s in students
    ) or 1.0
    objective = (1.0 - config.fairness_weight) * welfare
    if floor_var is not None:
        objective += config.fairness_weight * normaliser * floor_var

    model += (
        objective
        - config.load_penalty * pulp.lpSum(load_slack.values())
        - config.major_quota_penalty * pulp.lpSum(quota_slack.values()),
        "Maximize_Blended_Welfare"
    )

    # Eq 2 — Classroom capacity, against ML-adjusted virtual capacity.
    # v_j = floor(s_j / (1 - d_j)) is a constant computed before the solve, so
    # the melt prediction changes the bound without changing the model class.
    melt_rates = melt_rates or {}
    for course in catalog.electives:
        seats = virtual_capacity(
            catalog.capacities[course], melt_rates.get(course, 0.0), config.max_melt_rate
        )
        model += (
            pulp.lpSum(x[s.sid, course] for s in students if (s.sid, course) in x) <= seats,
            f"Capacity_{course}"
        )

    # Eq 3 — Phase 1 academic unit cap
    for student in students:
        model += (
            pulp.lpSum(catalog.units[c] * x[student.sid, c] for c in eligible[student.sid])
            <= config.max_units,
            f"Unit_Cap_{student.sid}"
        )

    # Eq 4 — Time-conflict exclusions
    for student in students:
        allowed_set = set(eligible[student.sid])
        for idx, (first, second) in enumerate(catalog.conflicts):
            if first in allowed_set and second in allowed_set:
                model += (
                    x[student.sid, first] + x[student.sid, second] <= 1,
                    f"Time_Conflict_{student.sid}_{idx}"
                )

    # Eq 5 — Minimum course load, capped at what the unit budget can hold.
    # Demanding a load the budget cannot fit is not a tight constraint but an
    # impossible one; it destroys the LP bound and stalls branch-and-bound.
    for student in students:
        floor = min(
            config.min_courses,
            max_courses_under_budget(eligible[student.sid], catalog.units, config.max_units)
        )
        model += (
            pulp.lpSum(x[student.sid, c] for c in eligible[student.sid])
            + load_slack[student.sid] >= floor,
            f"Min_Load_{student.sid}"
        )

    # Eq 7 — Corequisite / lecture-lab bundling. With both variables binary the
    # equality admits only (0,0) and (1,1), so a lecture is never assigned
    # without its lab. This captures a nonlinear complementarity linearly.
    for idx, (lecture, lab) in enumerate(corequisites):
        for student in students:
            if (student.sid, lecture) in x and (student.sid, lab) in x:
                model += (
                    x[student.sid, lecture] - x[student.sid, lab] == 0,
                    f"Coreq_{student.sid}_{idx}"
                )

    # Eq 8 — Major quotas as a cap on non-major enrollment. Always feasible,
    # unlike a hard MAnalytics minimum, which is infeasible whenever too few
    # MAnalytics students rank the course.
    for course, reserved in catalog.quotas.items():
        model += (
            pulp.lpSum(
                x[s.sid, course] for s in students
                if not s.is_manalytics and (s.sid, course) in x
            ) <= max(catalog.capacities[course] - reserved, 0) + quota_slack[course],
            f"Reserved_Seats_{course}"
        )

    model.solve(pulp.PULP_CBC_CMD(
        msg=False,
        gapRel=config.gap_relative,
        timeLimit=config.time_limit_seconds
    ))
    return _build_solution(model, students, catalog, x, ceilings)
```

### Solver configuration and performance

The engine terminates at a relative optimality gap of 0.5% by default, so results are reported as **near-optimal (within 0.5% of the proven optimum)** rather than as exact optima. On the Spring 2026 catalog with a 250-student cohort the model comprises 1,241 binary variables and 518 constraints, and solves in **0.5 seconds**; forcing an exact solve (gap 0) takes 77 seconds for a 0.34% welfare improvement.

Setting `fairness_weight = 0.25` raises the worst-served student from 58% to 73% of their achievable satisfaction and lowers the Gini coefficient of schedule quality from 0.048 to 0.040, at no measurable aggregate cost.

Supplying melt rates exercises the Section VIII integration end to end. Using each course's mean pre-2026 drop rate as a stand-in for the trained model, virtual capacity raises **seats filled from 670 to 695** and lowers **unmet demand from 321 to 296** on the 250-student cohort. The effect concentrates exactly where the melt data says it should — INDENG C253, whose historical melt of 31.3% is clamped to the 30% guard, expands from 75 seats to 107:

| Course | Seats | Melt | Virtual | Assigned (raw → adjusted) |
|---|---|---|---|---|
| INDENG C253 | 75 | 31.3% → 30% | 107 | 75 → 107 |
| INDENG 290 #03 | 75 | 14.3% | 87 | 75 → 87 |
| INDENG 256 | 90 | 14.5% | 105 | 88 → 88 |
| INDENG 223 | 65 | 0.0% | 65 | 60 → 60 |

Courses with no historical melt are left untouched, confirming the substitution is inert where the prediction is zero.

The backend is covered by **94 automated tests**, including one per constraint in the formulation, the equity/efficiency behaviour of the fairness term, and whole-cohort invariant checks (no oversubscription, no unit overrun, no unearned prerequisite, all reservations respected) against the real 2026 catalog.
