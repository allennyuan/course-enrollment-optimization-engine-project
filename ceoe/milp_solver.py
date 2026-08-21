"""Section V — Python backend core implementation (via PuLP).

Direct implementation of the Section IV formulation:

    max  sum_i sum_c  sigma_i * w_ic * x_ic          (Eq 1)
    s.t. sum_i x_ic            <= U_c   for all c    (Eq 2)  capacity
         sum_c u_c * x_ic      <= M_i   for all i    (Eq 3)  unit cap
         x_i,c1 + x_i,c2       <= 1     (c1,c2) in C (Eq 4)  time conflicts
         sum_c x_ic            >= L     for all i    (Eq 5)  minimum load
         x_ic                  = 0      c not eligible(Eq 6) prerequisites
         x_i,lec - x_i,lab     = 0                   (Eq 7)  corequisite bundling
         seats reserved for MAnalytics                (Eq 8)  major quotas
         x_ic in {0, 1}

Three deliberate departures from the whiteboard formulation, each of which
turns an infeasible model into a diagnosable one:

1. Eq 6 is enforced by *not creating* the variable rather than by pinning it to
   zero. Identical feasible region, but it drops the model from |I|x|J| columns
   to only the legal (student, course) pairs, and it makes "why did I not get
   this class?" answerable without reading the LP file.
2. Eq 5 carries a penalised slack variable. A hard minimum-load floor is the
   single most common source of `Infeasible` in course assignment: one student
   with an exhausted eligible set makes the *entire cohort's* schedule
   unsolvable, and CBC reports nothing about who caused it. The slack keeps the
   model solvable and names the affected students in the diagnostics.
3. Eq 8 defaults to reserved-seat semantics (cap non-MAnalytics enrollment at
   U_c - q_c) rather than a hard MAnalytics floor. A floor is infeasible
   whenever fewer than q_c MAnalytics students rank the course -- which the
   2026 data does exhibit, e.g. INDENG 230 reserves 66 of 130 seats. Set
   `quota_mode="hard_min"` for the literal Eq 8; it is slacked too.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import pulp

from .data_loader import Catalog

MANALYTICS = "MAnalytics"

# UI rank -> ordinal utility, per Section IV: Rank 1 = 100 ... Rank 5 = 20, unranked = 0.
DEFAULT_RANK_POINTS: tuple[int, ...] = (100, 80, 60, 40, 20)


@dataclass(frozen=True)
class Student:
    """One bidder. `ranking` is ordinal: index 0 is the student's first choice."""

    sid: str
    program: str = "MEng"
    is_graduating: bool = False
    completed: frozenset[str] = frozenset()
    ranking: tuple[str, ...] = ()

    @property
    def is_manalytics(self) -> bool:
        return self.program == MANALYTICS

    def utility(self, course: str, rank_points: Sequence[int]) -> int:
        """w_ic — ordinal points for `course`, 0 if unranked."""
        try:
            position = self.ranking.index(course)
        except ValueError:
            return 0
        return rank_points[position] if position < len(rank_points) else 0


@dataclass(frozen=True)
class SolverConfig:
    """Administrative policy knobs. Every Section IV constraint can be disabled
    individually so the admin dashboard can show what each one actually costs."""

    max_units: int = 12                     # M_i, Phase 1 cap
    min_courses: int = 3                    # L, minimum elective load
    rank_points: tuple[int, ...] = DEFAULT_RANK_POINTS
    senior_multiplier: float = 1.5          # sigma_i for graduating students
    quota_mode: str = "reserved"            # "reserved" | "hard_min" | "off"
    allow_unranked: bool = False            # may the solver assign a course nobody ranked?
    # Equity–efficiency blend. 0.0 = pure utilitarian (maximise the sum, blind to
    # distribution); 1.0 = pure Rawlsian maximin (maximise the worst-off
    # student's normalised satisfaction). Intermediate values maximise
    #     (1 - w) * total welfare  +  w * (worst-off satisfaction)
    # which keeps the model linear because the maximin is encoded with a single
    # auxiliary variable rather than a nonlinear min().
    fairness_weight: float = 0.0
    # Section VIII integration. Melt rates inflate each course's capacity into a
    # *virtual* capacity, so the solver fills against expected census enrollment
    # rather than raw seats. `max_melt_rate` caps the inflation so one noisy
    # prediction cannot badly overbook a room; 0.30 permits at most ~43% over.
    max_melt_rate: float = 0.30
    enforce_capacity: bool = True
    enforce_unit_cap: bool = True
    enforce_conflicts: bool = True
    enforce_min_load: bool = True
    enforce_core_load: bool = True          # core courses consume units and block slots
    # Slack penalties are *calibrated*, not arbitrary big-Ms. They must exceed the
    # utility of the best single course (max(rank_points) * senior_multiplier = 150)
    # so the solver never sells a student's minimum load for a better class, but
    # staying close to that bound keeps the LP relaxation tight. At 500 the penalty
    # term swamped the welfare term and CBC needed >120s on a 250-student cohort;
    # at 200 the same instance closes in under a second. See `calibrated_penalty`.
    min_load_penalty: float | None = None   # None -> calibrated_penalty()
    quota_penalty: float | None = None      # None -> calibrated_penalty()
    gap_relative: float = 0.005             # accept within 0.5% of the proven optimum
    time_limit_seconds: int | None = 120
    threads: int | None = None
    msg: bool = False

    def calibrated_penalty(self) -> float:
        """Smallest penalty that dominates any single-course utility gain."""
        return max(self.rank_points) * max(self.senior_multiplier, 1.0) * 1.35

    @property
    def load_penalty(self) -> float:
        return self.calibrated_penalty() if self.min_load_penalty is None else self.min_load_penalty

    @property
    def major_quota_penalty(self) -> float:
        return self.calibrated_penalty() if self.quota_penalty is None else self.quota_penalty

    def __post_init__(self) -> None:
        if self.quota_mode not in {"reserved", "hard_min", "off"}:
            raise ValueError(f"quota_mode must be reserved|hard_min|off, got {self.quota_mode!r}")
        if not 0.0 <= self.fairness_weight <= 1.0:
            raise ValueError(f"fairness_weight must be in [0,1], got {self.fairness_weight}")
        if not 0.0 <= self.max_melt_rate < 1.0:
            raise ValueError(f"max_melt_rate must be in [0,1), got {self.max_melt_rate}")
        if self.min_courses < 0 or self.max_units < 0:
            raise ValueError("min_courses and max_units must be non-negative")
        if not self.rank_points:
            raise ValueError("rank_points must not be empty")


@dataclass
class StudentOutcome:
    sid: str
    program: str
    is_graduating: bool
    assigned: list[str]
    units: int
    utility: float
    ranks_received: list[int]       # 1-indexed ranks the student actually got
    missed: list[str]               # ranked but not assigned
    shortfall: int                  # unmet minimum-load slack for this student

    @property
    def got_top_choice(self) -> bool:
        return 1 in self.ranks_received


@dataclass
class CourseOutcome:
    code: str
    capacity: int | None
    assigned: int
    manalytics_assigned: int
    reserved: int
    demand: int                     # how many eligible students ranked it
    unmet_demand: int

    @property
    def fill_rate(self) -> float | None:
        if not self.capacity:
            return None
        return self.assigned / self.capacity


@dataclass
class Solution:
    status: str
    objective: float | None
    assignments: dict[str, list[str]]
    students: list[StudentOutcome] = field(default_factory=list)
    courses: list[CourseOutcome] = field(default_factory=list)
    quota_shortfalls: dict[str, int] = field(default_factory=dict)
    load_shortfalls: dict[str, int] = field(default_factory=dict)
    conflicts_applied: list[tuple[str, str]] = field(default_factory=list)
    solve_seconds: float = 0.0
    n_variables: int = 0
    n_constraints: int = 0
    warnings: list[str] = field(default_factory=list)
    min_courses: int | None = None
    # Students whose minimum-load floor had to be lowered because their unit
    # budget cannot physically hold `min_courses` courses. sid -> achievable count.
    unreachable_floor: dict[str, int] = field(default_factory=dict)
    # Equity diagnostics. `satisfaction` maps sid -> achieved fraction of that
    # student's own best achievable utility; the summary statistics below are
    # what make the utilitarian/egalitarian trade-off visible.
    satisfaction: dict[str, float] = field(default_factory=dict)

    def equity(self) -> dict[str, float]:
        """Distributional summary: how evenly satisfaction was spread."""
        ratios = sorted(self.satisfaction.values())
        if not ratios:
            return {}
        count = len(ratios)
        mean = sum(ratios) / count
        # Gini coefficient on the satisfaction ratios (0 = perfectly equal).
        weighted = sum((index + 1) * value for index, value in enumerate(ratios))
        gini = (2 * weighted) / (count * sum(ratios)) - (count + 1) / count if sum(ratios) else 0.0
        return {
            "min": round(ratios[0], 3),
            "p10": round(ratios[max(0, count // 10 - 1)], 3),
            "median": round(ratios[count // 2], 3),
            "mean": round(mean, 3),
            "gini": round(gini, 3),
            "pct_below_half": round(100 * sum(r < 0.5 for r in ratios) / count, 1),
        }

    @property
    def is_optimal(self) -> bool:
        return self.status == "Optimal"

    def summary(self) -> dict[str, float | int | str]:
        """Headline numbers for the admin dashboard."""
        n = len(self.students) or 1
        placed = [s for s in self.students if s.assigned]
        return {
            "status": self.status,
            "objective": round(self.objective, 1) if self.objective is not None else None,
            "students": len(self.students),
            "students_placed": len(placed),
            "avg_courses": round(sum(len(s.assigned) for s in self.students) / n, 2),
            "avg_units": round(sum(s.units for s in self.students) / n, 2),
            "pct_top_choice": round(100 * sum(s.got_top_choice for s in self.students) / n, 1),
            "pct_full_load": round(
                100 * sum(len(s.assigned) >= self.min_courses for s in self.students) / n, 1
            ) if self.min_courses is not None else None,
            "seats_used": sum(c.assigned for c in self.courses),
            "unmet_demand": sum(c.unmet_demand for c in self.courses),
            "solve_seconds": round(self.solve_seconds, 2),
        }


def _eligible_courses(
    student: Student,
    catalog: Catalog,
    config: SolverConfig,
    core_codes: Sequence[str],
) -> list[str]:
    """The columns we create for this student — Eq 6 applied at build time.

    A course is eligible when the student has its prerequisites, it does not
    collide with a mandatory core course, and (unless `allow_unranked`) the
    student actually ranked it.
    """
    eligible = catalog.eligible_courses(set(student.completed))

    if not config.allow_unranked:
        eligible &= set(student.ranking)

    if config.enforce_core_load and config.enforce_conflicts:
        patterns = catalog.patterns
        for core in core_codes:
            core_pattern = patterns.get(core)
            if core_pattern is None:
                continue
            eligible = {
                code for code in eligible
                if patterns.get(code) is None or not patterns[code].overlaps(core_pattern)
            }
    return sorted(eligible)


def virtual_capacity(seats: int | None, melt_rate: float, cap: float) -> int | None:
    """Inflate raw seats into the capacity the solver should actually fill.

    Section VIII predicts a melt rate d_j — the fraction of assigned students
    expected to drop before census. Filling to exactly `seats` therefore leaves
    a course measurably under-enrolled at census (historical mean melt is 15%,
    and reaches 59% on individual offerings). The controlled-overbooking bound is

        v_j = floor(s_j / (1 - d_j))

    `cap` bounds d_j so a single noisy prediction cannot dramatically overbook a
    room. Returns None unchanged for uncapped sections, and never returns fewer
    seats than the room actually has.
    """
    if seats is None:
        return None
    melt = min(max(melt_rate, 0.0), cap)
    if melt <= 0:
        return seats
    return max(seats, int(seats / (1.0 - melt)))


def best_achievable_utility(
    student: "Student",
    eligible: Sequence[str],
    units: dict[str, int],
    conflicts: Sequence[tuple[str, str]],
    budget: int,
    rank_points: Sequence[int],
) -> float:
    """Utility student `i` would receive with no competition at all — their U_i^max.

    This is the denominator that makes cross-student fairness comparisons
    meaningful. Comparing raw utilities is misleading: a student who ranked five
    courses can reach 300 points while one who ranked two tops out at 180, so a
    raw minimum-utility floor would be permanently pinned by the second student
    and would buy no actual fairness. Normalising each student against their own
    ceiling asks the right question — "what fraction of the best you could
    possibly have done did you actually get?"

    Exact by enumeration: students rank at most 5 courses, so there are at most
    2^5 = 32 subsets to check against the unit budget and conflict set.
    """
    ranked = [c for c in eligible if c in student.ranking]
    if not ranked:
        return 0.0

    conflict_set = {frozenset(pair) for pair in conflicts}
    best = 0.0
    for mask in range(1 << len(ranked)):
        bundle = [ranked[b] for b in range(len(ranked)) if mask & (1 << b)]
        if sum(units.get(c, 0) for c in bundle) > budget:
            continue
        if any(
            frozenset((first, second)) in conflict_set
            for idx, first in enumerate(bundle)
            for second in bundle[idx + 1:]
        ):
            continue
        best = max(best, sum(student.utility(c, rank_points) for c in bundle))
    return best


def max_courses_under_budget(
    eligible: Sequence[str], units: dict[str, int], budget: int
) -> int:
    """Most courses a student can physically hold inside their unit budget.

    Maximising *count* under a single unit budget is the cardinality knapsack,
    for which taking cheapest-first is exactly optimal — no DP required.

    This matters more than it looks. With max_units=12 and a mandatory 3-unit
    core, the elective budget is 9 units: three 3-unit courses fit, but a student
    who ranked the 4-unit INDENG 242B can hold at most two (4+3=7; 4+3+3=10 > 9).
    Demanding 3 from that student is not a tight constraint, it is an impossible
    one, and charging penalty for it inflates the objective by a constant while
    destroying CBC's bound — the 250-student instance went from <1s to >120s.
    Capping each student's floor at what is achievable removes the phantom
    penalty and keeps the shortfall report honest.
    """
    if budget <= 0:
        return 0
    count = 0
    for cost in sorted(units.get(code, 0) for code in eligible):
        if cost <= 0 or budget - cost < 0:
            if cost > 0:
                break
            continue
        budget -= cost
        count += 1
    return count


def _core_units(catalog: Catalog, core_codes: Sequence[str], config: SolverConfig) -> int:
    """Units every student spends on mandatory courses before electives."""
    if not config.enforce_core_load:
        return 0
    return sum(catalog.units.get(code, 0) for code in core_codes)


def solve_enrollment(
    students: Iterable[Student],
    catalog: Catalog,
    config: SolverConfig | None = None,
    corequisites: Sequence[tuple[str, str]] = (),
    melt_rates: dict[str, float] | None = None,
) -> Solution:
    """Solve one term's assignment. This is the function the admin button calls.

    Args:
        students: the cohort, each with an ordinal ranking and a transcript.
        catalog: the term's offerings (see `data_loader.load_catalog`).
        config: administrative policy. Defaults to Phase 1 policy.
        corequisites: (lecture, lab) pairs bundled by Eq 7.

    Returns a `Solution` whose diagnostics explain the outcome even when the
    model is infeasible or the load floor could not be met.
    """
    config = config or SolverConfig()
    students = list(students)
    warnings: list[str] = []

    electives = catalog.electives
    core_codes = catalog.core
    if not electives:
        return Solution(
            status="Undefined", objective=None, assignments={s.sid: [] for s in students},
            warnings=[f"No biddable electives in {catalog.semester} {catalog.year}."],
            min_courses=config.min_courses,
        )

    units = catalog.units
    capacities = catalog.capacities
    core_units = _core_units(catalog, core_codes, config)
    unit_budget = config.max_units - core_units
    if unit_budget < 0:
        warnings.append(
            f"Core courses ({core_units}u) already exceed the {config.max_units}u cap; "
            "no elective budget remains."
        )
        unit_budget = 0

    # ---- 1. Initialise the maximisation problem --------------------------
    model = pulp.LpProblem("Advanced_IEOR_Enrollment_Optimization", pulp.LpMaximize)

    # ---- 2. Binary decision variables x_ic, created only where legal ------
    eligible: dict[str, list[str]] = {}
    x: dict[tuple[str, str], pulp.LpVariable] = {}
    for student in students:
        allowed = _eligible_courses(student, catalog, config, core_codes)
        eligible[student.sid] = allowed
        for course in allowed:
            x[student.sid, course] = pulp.LpVariable(
                f"assign_{student.sid}_{course}".replace(" ", "_").replace("#", "n"),
                cat=pulp.LpBinary,
            )

    if not x:
        warnings.append(
            "No student is eligible for any offered elective — check transcripts, "
            "prerequisites, and whether rankings were submitted."
        )

    # ---- 3. Objective: weighted social welfare, less policy slack ---------
    welfare = pulp.lpSum(
        (config.senior_multiplier if student.is_graduating else 1.0)
        * student.utility(course, config.rank_points)
        * x[student.sid, course]
        for student in students
        for course in eligible[student.sid]
    )

    # Both slacks are continuous, not integer. At any optimum the penalty drives
    # each to exactly max(0, requirement - sum of binaries), which is already an
    # integer — so declaring them integral only adds branching work for CBC
    # without changing the feasible optimum.
    load_slack: dict[str, pulp.LpVariable] = {}
    if config.enforce_min_load and config.min_courses > 0:
        load_slack = {
            student.sid: pulp.LpVariable(
                f"load_slack_{student.sid}", lowBound=0, upBound=config.min_courses,
                cat=pulp.LpContinuous,
            )
            for student in students
        }

    quota_slack: dict[str, pulp.LpVariable] = {}
    if config.quota_mode == "hard_min":
        quota_slack = {
            course: pulp.LpVariable(
                f"quota_slack_{course}".replace(" ", "_").replace("#", "n"),
                lowBound=0, upBound=float(catalog.quotas[course]), cat=pulp.LpContinuous,
            )
            for course in catalog.quotas
            if course in capacities
        }

    # ---- 3b. Fairness: Rawlsian maximin on normalised satisfaction ---------
    # The plain objective is utilitarian — it maximises the sum and is therefore
    # indifferent between (200, 100) and (150, 150). To express a preference for
    # the second, introduce one auxiliary variable `floor` bounded below every
    # student's satisfaction ratio, and reward it. min() is nonlinear, but
    # "floor <= r_i for all i, and floor is rewarded" is exactly equivalent and
    # linear: the solver pushes floor up to min_i r_i on its own.
    conflicts = catalog.conflicts if config.enforce_conflicts else []
    ceilings: dict[str, float] = {}
    floor_var = None
    if config.fairness_weight > 0:
        for student in students:
            ceilings[student.sid] = best_achievable_utility(
                student, eligible[student.sid], units, conflicts,
                unit_budget, config.rank_points,
            )
        floor_var = pulp.LpVariable("satisfaction_floor", lowBound=0, upBound=1,
                                    cat=pulp.LpContinuous)
        for student in students:
            ceiling = ceilings[student.sid]
            if ceiling <= 0:
                # A student who ranked nothing reachable has no achievable
                # satisfaction; including them would peg the floor at 0 and
                # silence the fairness term for everyone else.
                continue
            model += (
                floor_var * ceiling
                <= pulp.lpSum(
                    student.utility(course, config.rank_points) * x[student.sid, course]
                    for course in eligible[student.sid]
                ),
                f"Satisfaction_Floor_{student.sid}",
            )

    # Scale the maximin term onto the welfare scale so `fairness_weight` reads as
    # a true 0–1 blend and the slack penalties keep their calibrated meaning.
    total_ceiling = sum(
        (config.senior_multiplier if s.is_graduating else 1.0) * ceilings.get(s.sid, 0.0)
        for s in students
    ) or 1.0

    objective = (1.0 - config.fairness_weight) * welfare
    if floor_var is not None:
        objective += config.fairness_weight * total_ceiling * floor_var

    model += (
        objective
        - config.load_penalty * pulp.lpSum(load_slack.values())
        - config.major_quota_penalty * pulp.lpSum(quota_slack.values()),
        "Maximize_Weighted_Social_Welfare",
    )

    # ---- 4. Eq 2 — classroom capacity, against ML virtual capacity --------
    # Section VIII's melt predictions enter here and nowhere else. v_j is a
    # constant resolved before the solve, so the model class is unchanged; with
    # no predictions supplied this reduces exactly to the raw seat count.
    melt_rates = melt_rates or {}
    effective_capacity = {
        course: virtual_capacity(
            capacities.get(course), melt_rates.get(course, 0.0), config.max_melt_rate
        )
        for course in electives
    }
    if config.enforce_capacity:
        for course in electives:
            seats = effective_capacity[course]
            if seats is None:
                continue  # uncapped section; nothing to bind
            model += (
                pulp.lpSum(
                    x[student.sid, course]
                    for student in students
                    if (student.sid, course) in x
                ) <= seats,
                f"Capacity_{course}",
            )

    # ---- 5. Eq 3 — Phase 1 unit cap --------------------------------------
    if config.enforce_unit_cap:
        for student in students:
            model += (
                pulp.lpSum(
                    units[course] * x[student.sid, course]
                    for course in eligible[student.sid]
                ) <= unit_budget,
                f"Unit_Cap_{student.sid}",
            )

    # ---- 6. Eq 4 — time-conflict exclusions ------------------------------
    # `conflicts` was resolved earlier, alongside the fairness ceilings.
    if conflicts:
        for student in students:
            allowed = set(eligible[student.sid])
            for index, (first, second) in enumerate(conflicts):
                if first in allowed and second in allowed:
                    model += (
                        x[student.sid, first] + x[student.sid, second] <= 1,
                        f"Time_Conflict_{student.sid}_{index}",
                    )

    # ---- 7. Eq 5 — minimum course load (capped at what is achievable) -----
    unreachable_floor: dict[str, int] = {}
    if load_slack:
        for student in students:
            achievable = min(
                len(eligible[student.sid]),
                max_courses_under_budget(eligible[student.sid], units, unit_budget)
                if config.enforce_unit_cap else len(eligible[student.sid]),
            )
            floor = min(config.min_courses, achievable)
            if floor < config.min_courses:
                unreachable_floor[student.sid] = floor
            if floor <= 0:
                load_slack.pop(student.sid, None)
                continue
            model += (
                pulp.lpSum(x[student.sid, course] for course in eligible[student.sid])
                + load_slack[student.sid] >= floor,
                f"Min_Load_{student.sid}",
            )
        # Slacks for dropped students would sit unconstrained at 0; rebuild the
        # objective's slack term only if any were removed.
        if len(load_slack) != len(students):
            model.objective = (
                welfare
                - config.load_penalty * pulp.lpSum(load_slack.values())
                - config.major_quota_penalty * pulp.lpSum(quota_slack.values())
            )

    # Eq 6 (prerequisites) is enforced structurally: ineligible columns do not exist.

    # ---- 8. Eq 7 — corequisite / lecture-lab bundling ---------------------
    for index, (lecture, lab) in enumerate(corequisites):
        for student in students:
            if (student.sid, lecture) in x and (student.sid, lab) in x:
                model += (
                    x[student.sid, lecture] - x[student.sid, lab] == 0,
                    f"Coreq_{student.sid}_{index}",
                )
            elif (student.sid, lecture) in x or (student.sid, lab) in x:
                # Only half the bundle is reachable, so neither half may be taken.
                present = lecture if (student.sid, lecture) in x else lab
                model += (x[student.sid, present] == 0, f"Coreq_Broken_{student.sid}_{index}")

    # ---- 9. Eq 8 — major quotas / seat reservations ----------------------
    if config.quota_mode != "off":
        for course, reserved in catalog.quotas.items():
            if course not in capacities:
                continue
            if config.quota_mode == "reserved":
                seats = capacities.get(course)
                if seats is None:
                    continue
                model += (
                    pulp.lpSum(
                        x[student.sid, course]
                        for student in students
                        if not student.is_manalytics and (student.sid, course) in x
                    ) <= max(seats - reserved, 0),
                    f"Reserved_Seats_{course}",
                )
            else:  # hard_min — the literal Eq 8, slacked so it stays diagnosable
                model += (
                    pulp.lpSum(
                        x[student.sid, course]
                        for student in students
                        if student.is_manalytics and (student.sid, course) in x
                    ) + quota_slack[course] >= reserved,
                    f"Major_Quota_{course}",
                )

    if unreachable_floor:
        worst = min(unreachable_floor.values())
        warnings.append(
            f"{len(unreachable_floor)} student(s) cannot reach the {config.min_courses}-course "
            f"floor within {unit_budget} elective units (lowest achievable: {worst}). "
            "Their floor was reduced to what fits rather than penalised as a shortfall."
        )

    # ---- 10. Execute the CBC solver --------------------------------------
    solver = pulp.PULP_CBC_CMD(
        msg=config.msg,
        timeLimit=config.time_limit_seconds,
        gapRel=config.gap_relative,
        threads=config.threads,
    )
    started = time.perf_counter()
    model.solve(solver)
    elapsed = time.perf_counter() - started
    status = pulp.LpStatus[model.status]

    return _build_solution(
        model=model, status=status, elapsed=elapsed, students=students, catalog=catalog,
        config=config, eligible=eligible, x=x, load_slack=load_slack,
        quota_slack=quota_slack, conflicts=conflicts, warnings=warnings,
        unreachable_floor=unreachable_floor, ceilings=ceilings,
    )


def _value(variable: pulp.LpVariable | None) -> int:
    """Round a solved binary. CBC returns floats like 0.9999999998."""
    if variable is None:
        return 0
    raw = variable.varValue
    return 0 if raw is None else int(round(raw))


def _build_solution(*, model, status, elapsed, students, catalog, config, eligible, x,
                    load_slack, quota_slack, conflicts, warnings,
                    unreachable_floor=None, ceilings=None) -> Solution:
    """Turn the solved LP into the reporting objects the dashboard renders."""
    solved = status in {"Optimal", "Not Solved"} and pulp.value(model.objective) is not None
    assignments: dict[str, list[str]] = {}
    student_outcomes: list[StudentOutcome] = []
    load_shortfalls: dict[str, int] = {}

    for student in students:
        assigned = (
            [course for course in eligible[student.sid] if _value(x.get((student.sid, course)))]
            if solved else []
        )
        assignments[student.sid] = assigned
        ranks = sorted(
            student.ranking.index(course) + 1
            for course in assigned if course in student.ranking
        )
        shortfall = _value(load_slack.get(student.sid)) if solved else 0
        shortfall = max(shortfall, 0)
        if shortfall:
            load_shortfalls[student.sid] = shortfall
        student_outcomes.append(
            StudentOutcome(
                sid=student.sid,
                program=student.program,
                is_graduating=student.is_graduating,
                assigned=assigned,
                units=sum(catalog.units.get(course, 0) for course in assigned),
                utility=sum(student.utility(course, config.rank_points) for course in assigned),
                ranks_received=ranks,
                missed=[course for course in student.ranking if course not in assigned],
                shortfall=shortfall,
            )
        )

    course_outcomes: list[CourseOutcome] = []
    for course in catalog.electives:
        assigned_here = [s for s in students if course in assignments[s.sid]]
        demand = [s for s in students if course in eligible[s.sid] and course in s.ranking]
        course_outcomes.append(
            CourseOutcome(
                code=course,
                capacity=catalog.capacities.get(course),
                assigned=len(assigned_here),
                manalytics_assigned=sum(s.is_manalytics for s in assigned_here),
                reserved=catalog.quotas.get(course, 0),
                demand=len(demand),
                unmet_demand=len(demand) - len(assigned_here),
            )
        )

    quota_shortfalls = {
        course: _value(slack) for course, slack in quota_slack.items() if _value(slack)
    } if solved else {}

    # Satisfaction ratios are always reported, even on a purely utilitarian
    # solve — being able to see the distribution is the point, and it is what
    # makes a utilitarian and an egalitarian run directly comparable.
    if not ceilings:
        core_units = sum(catalog.units.get(c, 0) for c in catalog.core) \
            if config.enforce_core_load else 0
        budget = max(config.max_units - core_units, 0)
        ceilings = {
            student.sid: best_achievable_utility(
                student, eligible[student.sid], catalog.units, conflicts,
                budget, config.rank_points,
            )
            for student in students
        }
    satisfaction = {
        outcome.sid: (outcome.utility / ceilings[outcome.sid])
        if ceilings.get(outcome.sid) else 0.0
        for outcome in student_outcomes
    }

    if load_shortfalls:
        warnings.append(
            f"{len(load_shortfalls)} student(s) fell short of the {config.min_courses}-course "
            "minimum; see load_shortfalls."
        )
    if quota_shortfalls:
        warnings.append(
            f"{len(quota_shortfalls)} course(s) could not fill their MAnalytics quota; "
            "too few eligible MAnalytics students ranked them."
        )
    if status not in {"Optimal"}:
        warnings.append(f"Solver returned status {status!r} — results may be partial.")

    return Solution(
        status=status,
        objective=pulp.value(model.objective) if solved else None,
        assignments=assignments,
        students=student_outcomes,
        courses=course_outcomes,
        quota_shortfalls=quota_shortfalls,
        load_shortfalls=load_shortfalls,
        conflicts_applied=list(conflicts),
        solve_seconds=elapsed,
        n_variables=len(model.variables()),
        n_constraints=len(model.constraints),
        warnings=warnings,
        min_courses=config.min_courses,
        unreachable_floor=dict(unreachable_floor or {}),
        satisfaction=satisfaction,
    )


def policy_sweep(
    students: Sequence[Student],
    catalog: Catalog,
    base: SolverConfig | None = None,
    **overrides: Iterable,
) -> list[tuple[dict, Solution]]:
    """Re-solve across one policy dimension — the sensitivity view for the admin.

    >>> policy_sweep(cohort, catalog, max_units=[9, 12, 15])
    """
    base = base or SolverConfig()
    results = []
    for name, values in overrides.items():
        for value in values:
            config = replace(base, **{name: value})
            results.append(({name: value}, solve_enrollment(students, catalog, config)))
    return results
