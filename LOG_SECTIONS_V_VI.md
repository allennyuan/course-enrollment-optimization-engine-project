# V. Python Backend Core Implementation (via PuLP)

To validate our mathematical formulation, we constructed a functional prototype of the core optimization engine using the open-source Python operations research library **PuLP**, solved by the bundled CBC branch-and-cut solver. The engine ingests the Spring catalog directly from `Enrollment Data.xlsx`, so every parameter in the Section IV formulation — capacity `U_c`, units `u_c`, the reservation `q_c`, the conflict set `C`, and the prerequisite map — is derived from registrar data rather than hand-maintained.

## 1. Architecture of the Solve

The backend is organized into three layers so that the optimization logic never has to parse a spreadsheet:

- **Ingestion layer** (`data_loader.py`): one term's rows become a `Catalog` object exposing the Section IV sets and parameters. Course codes are normalized (the source file uses non-breaking spaces), unscheduled sections are excluded, and mandatory core courses are separated from biddable electives.
- **Schedule layer** (`schedule.py`): meeting patterns such as `"Mo, We 05:00 pm - 06:29 pm"` are parsed into day-sets and minute intervals, and the conflict set `C` is **derived** by pairwise interval intersection. We deliberately avoided a hand-maintained conflict list, which goes stale every time the registrar moves a section.
- **Optimization layer** (`milp_solver.py`): builds and solves the MILP, then returns a structured result object carrying per-student and per-course diagnostics rather than a bare dictionary.

## 2. The Core Solver

```python
def solve_enrollment(students, catalog, config=None, corequisites=()):
    model = pulp.LpProblem("Advanced_IEOR_Enrollment_Optimization", pulp.LpMaximize)

    # Binary decision variables x_ic — created only where the assignment is legal
    eligible, x = {}, {}
    for student in students:
        allowed = _eligible_courses(student, catalog, config, catalog.core)
        eligible[student.sid] = allowed
        for course in allowed:
            x[student.sid, course] = pulp.LpVariable(
                f"assign_{student.sid}_{course}", cat=pulp.LpBinary)

    # Eq 1 — Maximize weighted social welfare, less calibrated policy slack
    welfare = pulp.lpSum(
        (config.senior_multiplier if student.is_graduating else 1.0)
        * student.utility(course, config.rank_points) * x[student.sid, course]
        for student in students for course in eligible[student.sid])
    model += (welfare
              - config.load_penalty * pulp.lpSum(load_slack.values())
              - config.major_quota_penalty * pulp.lpSum(quota_slack.values()),
              "Maximize_Weighted_Social_Welfare")

    # Eq 2 — Classroom capacity
    for course in catalog.electives:
        model += (pulp.lpSum(x[s.sid, course] for s in students
                             if (s.sid, course) in x) <= capacities[course],
                  f"Capacity_{course}")

    # Eq 3 — Phase 1 unit cap, net of mandatory core coursework
    for student in students:
        model += (pulp.lpSum(units[c] * x[student.sid, c]
                             for c in eligible[student.sid]) <= unit_budget,
                  f"Unit_Cap_{student.sid}")

    # Eq 4 — Time-conflict exclusions
    for student in students:
        allowed = set(eligible[student.sid])
        for index, (first, second) in enumerate(catalog.conflicts):
            if first in allowed and second in allowed:
                model += (x[student.sid, first] + x[student.sid, second] <= 1,
                          f"Time_Conflict_{student.sid}_{index}")

    # Eq 5 — Minimum course load, capped at what the unit budget can hold
    for student in students:
        floor = min(config.min_courses,
                    max_courses_under_budget(eligible[student.sid], units, unit_budget))
        model += (pulp.lpSum(x[student.sid, c] for c in eligible[student.sid])
                  + load_slack[student.sid] >= floor, f"Min_Load_{student.sid}")

    # Eq 6 — Prerequisites are enforced structurally: ineligible columns do not exist.

    # Eq 7 — Corequisite / lecture-lab bundling
    for index, (lecture, lab) in enumerate(corequisites):
        for student in students:
            if (student.sid, lecture) in x and (student.sid, lab) in x:
                model += (x[student.sid, lecture] - x[student.sid, lab] == 0,
                          f"Coreq_{student.sid}_{index}")

    # Eq 8 — Major quotas as reserved seats
    for course, reserved in catalog.quotas.items():
        model += (pulp.lpSum(x[s.sid, course] for s in students
                             if not s.is_manalytics and (s.sid, course) in x)
                  <= max(capacities[course] - reserved, 0), f"Reserved_Seats_{course}")

    model.solve(pulp.PULP_CBC_CMD(msg=False, gapRel=config.gap_relative,
                                  timeLimit=config.time_limit_seconds))
    return _build_solution(...)
```

## 3. Three Deliberate Departures from the Whiteboard Formulation

Each of these converts a model that fails silently in production into one that answers a question.

**● Eq 6 is structural, not a constraint.** Rather than declaring the full `|I| × |J|` variable set and pinning ineligible assignments to zero, we never create those columns. The feasible region is identical, but the model drops to only the legal (student, course) pairs, and the question "why was I not given this class?" becomes answerable without reading the LP file.

**● Eq 5 carries a penalized slack variable.** A hard minimum-load floor is the single most common source of `Infeasible` in course assignment: one student with an exhausted eligible set makes the *entire cohort's* schedule unsolvable, and CBC reports nothing about who caused it. The slack keeps the model solvable and names the affected students in the diagnostics.

**● Eq 8 defaults to reserved-seat semantics.** A hard MAnalytics floor (`Σ x_ic ≥ q_c` over MAnalytics students) is infeasible whenever fewer than `q_c` MAnalytics students rank the course. This is not hypothetical — INDENG 230 reserves 66 of its 130 seats in Spring 2026. We therefore cap *non*-MAnalytics enrollment at `U_c − q_c`, which is always feasible and identical in operational meaning: the seats are held. The literal Eq 8 remains available via `quota_mode="hard_min"`, also slacked so that an unfillable quota is reported rather than fatal.

## 4. Computational Performance: A 121-Second Solve Reduced to 0.49 Seconds

Our first working prototype required **121 seconds** on a 250-student cohort — unacceptable for a dashboard that promises a result in seconds. Profiling showed the cause was not model size (1,241 columns is trivial) but an interaction between the minimum-load floor and the unit cap.

With `max_units = 12` and the mandatory 3-unit INDENG 243, every student has **9 elective units**. Three 3-unit courses fit exactly. But a student who ranked the 4-unit INDENG 242B can hold at most two (4 + 3 = 7 units; 4 + 3 + 3 = 10 > 9). Demanding three courses from that student is not a tight constraint — it is an impossible one. The solver paid penalty for the violation on every branch, which inflated the objective by a constant while destroying CBC's bound: the LP relaxation sat **168% above the true optimum**, so no gap tolerance could ever close it.

The fix is structural. `max_courses_under_budget()` computes the most courses a student can physically hold (the cardinality knapsack, for which cheapest-first is exactly optimal) and caps that student's floor at that number. Identical assignments, identical welfare, **121 s → 0.49 s**.

Two supporting optimizations in the same pass:

- **Slack variables are continuous, not integer.** At any optimum each slack equals `max(0, L − Σx)`, which is already integral because the binaries are. Declaring them integer only added branching work.
- **Penalties are calibrated rather than arbitrary.** A big-M of 500 swamped the welfare term. The penalty need only exceed the utility of the best single course (`max(rank_points) × σ = 150`), so we set it just above that bound and keep the LP relaxation tight.

## 5. Empirical Validation — Spring 2026, 250 Students

Run against the 2026 catalog (10 offered electives, 1 mandatory core, 250 graduate students per the Section IX cohort composition):

| Metric | Result |
| --- | --- |
| Solver status | Optimal (1,241 variables, 518 constraints) |
| Solve time | 0.49 s |
| Received their Rank 1 course | 93.6% |
| Average load | 2.68 courses / 8.36 units |
| Seats filled | 670 |
| Ranked but unplaced | 321 |

Every constraint was independently re-verified against the returned assignment: no course oversubscribed, no student over the unit cap, no course granted without its prerequisites, no conflicting pair co-assigned, and every reservation respected. The reserved-seat constraint binds exactly on INDENG 256 (90 seats, 43 reserved, 47 non-MAnalytics assigned), confirming Eq 8 is doing real work rather than sitting slack.

The engine is covered by **87 automated tests**, including one per constraint in the formulation and whole-cohort invariant checks against the real 2026 catalog.

## 6. Policy Finding: The 4-Course Minimum Is Unsatisfiable

Our sensitivity sweep surfaced a defect in the draft parameters that must be resolved before Phase 1 opens.

**A 4-course minimum combined with a 12-unit cap cannot be satisfied by any student.** Four courses require at least 12 units; the mandatory 3-unit core consumes 3, leaving 9. The floor is arithmetically unreachable for the entire cohort:

| Minimum load | Avg. courses | % meeting floor | Students for whom floor is unreachable |
| --- | --- | --- | --- |
| 2 | 2.60 | 100.0% | 0 |
| 3 | 2.68 | 68.0% | 41 |
| **4** | **2.68** | **0.0%** | **250** |

The corresponding unit-cap sweep shows where the cap stops binding:

| Max units | Avg. courses | Avg. units | Received Rank 1 |
| --- | --- | --- | --- |
| 9 | 2.00 | 6.00 | 85.6% |
| 12 | 2.68 | 8.36 | 93.6% |
| 15 | 2.87 | 9.12 | 96.0% |
| 18 | 2.88 | 9.14 | 96.0% |

**Recommendation:** adopt a **3-course floor at the 12-unit cap**. If a 4-course floor is required by program policy, the cap must rise to 15 units, which also buys 2.4 percentage points of first-choice satisfaction. Raising the cap beyond 15 yields nothing, since students rank at most five courses.

---

# VI. Phase 1 Static Elicitation: The Plotly Dash UI Strategy

To house the MILP optimization brain, we engineered a full-stack interface using the enterprise-grade Python framework **Plotly Dash**, backed by a SQLite ballot store.

## 1. Dual-Entry Asynchronous Design (Mitigating Server Failure)

Legacy systems crash when thousands of students click "Enroll" simultaneously. Our architecture resolves concurrency failure through asynchronous separation:

**● Student Terminal (UI):** Students have a 7-day window to submit ordinal preferences. Submitting performs a single-row `INSERT` against a local database in WAL mode, where concurrent readers never block and the sole writer holds the lock for microseconds. **Zero algorithms are executed during this phase.**

**● Admin Dashboard:** Once the portal closes, the administrator clicks "Execute Global Optimization." The backend MILP solver computes the optimal schedule for the entire cohort in under a second, entirely avoiding high-concurrency client requests.

This separation is not merely documented but **enforced by test**: `test_student_path_never_invokes_the_solver` monkeypatches `solve_enrollment` to raise an exception, then exercises the full student write path. Any future change that pulls optimization into the elicitation path fails the build.

## 2. Elicitation-Time Eligibility Filtering

The single most valuable piece of UI logic is not cosmetic — it is operations research. Each rank dropdown is filtered live to the courses the student is actually eligible for, given the transcript they enter:

- **Prerequisites are applied at elicitation time.** Eq 6 would silently discard an ineligible bid at solve time, which the student experiences as the system losing their preference. Catching it in the dropdown converts a support ticket into a non-event.
- **A course already ranked is removed from the other four dropdowns**, making duplicate rankings structurally impossible rather than validated after the fact.
- **The unit budget is previewed live.** Given the current ballot, the interface states how many of the ranked courses can be held simultaneously — surfacing the 9-unit reality from Section V before the student submits, not after results are published.
- **Schedule collisions are flagged.** Where two ranked courses overlap, the interface names both meeting patterns and explains that the solver will grant the higher-ranked one.

## 3. Implementation

```python
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

@app.callback(
    [Output(f"rank-{i}", "options") for i in range(1, N_RANKS + 1)],
    [Input(f"rank-{i}", "value") for i in range(1, N_RANKS + 1)],
    State("transcript-input", "value"))
def filter_rank_options(*args):
    """Offer each rank only eligible courses not already chosen elsewhere."""
    picks, transcript = list(args[:N_RANKS]), args[N_RANKS] or []
    catalog = load_catalog(DEFAULT_YEAR, SEMESTER)
    eligible = sorted(catalog.eligible_courses(set(transcript)) - set(transcript))
    return [[{"label": f"{c} ({catalog.units[c]}u · {catalog.courses[c].raw_time_slot})",
              "value": c}
             for c in eligible
             if c not in {p for j, p in enumerate(picks) if p and j != i}]
            for i in range(N_RANKS)]

@app.callback(Output("student-msg", "children"), Input("submit-btn", "n_clicks"), ...)
def save_preferences(_clicks, sid, program, graduating, transcript, *ranks):
    """The entire student-side write path: validate, then one INSERT."""
    ranking = [course for course in ranks if course]
    if not (sid or "").strip():
        return dbc.Alert("Enter your student ID before submitting.", color="danger")
    store.submit(sid=sid, program=program, ranking=ranking,
                 completed=transcript or [], is_graduating=bool(graduating))
    return dbc.Alert("Preferences recorded. Zero optimisation executed.", color="success")

@app.callback([Output("admin-results", "children"), Output("last-solution", "data")],
              Input("admin-btn", "n_clicks"), ...)
def run_milp(_clicks, year, max_units, min_courses, senior_mult, quota_mode, toggles):
    """Execute the Section V solver over every ballot and render the outcome."""
    catalog  = load_catalog(year, SEMESTER)
    students = store.load_students(term_year=year, term_semester=SEMESTER)
    solution = solve_enrollment(students, catalog, SolverConfig(
        max_units=max_units, min_courses=min_courses,
        senior_multiplier=senior_mult, quota_mode=quota_mode, ...))
    return render_dashboard(solution), assignment_rows(solution)
```

## 4. Administrative Control Surface

The Admin Dashboard exposes every policy parameter as a live control — the Phase 1 unit cap, the minimum course load, the seniority multiplier `σ`, the quota regime, and an individual switch for each of Eq 2 through Eq 5. This is what makes the sensitivity analysis in Section V.6 reproducible by a non-technical administrator: the marginal cost of any single administrative rule can be measured by toggling it and re-solving.

Results render as executive KPIs (solver status, solve time, first-choice satisfaction, average load, seats filled, unmet demand), a capacity-versus-assignment chart, a rank-satisfaction distribution, a per-course outcome table, and a filterable, sortable assignment grid with CSV export for the registrar.

## 5. Verification

The interface was exercised end-to-end against the seeded 250-student cohort. The full pipeline — ballot ingestion, MILP solve, and dashboard render — completes in **0.5 seconds**, returning Optimal status with 93.6% first-choice satisfaction. All Dash callbacks are covered by automated tests that call them directly as plain functions, including prerequisite filtering, duplicate suppression, submission validation, and the no-solver-during-elicitation guarantee.

## 6. Data Handling Notes for the Team

Three properties of `Enrollment Data.xlsx` required defensive handling and are worth flagging to anyone else consuming this file:

**●** Course codes contain **non-breaking spaces** (`INDENG\xa0290\xa0#01`). Any comparison against a hand-typed string silently fails. Codes are normalized on ingest.

**●** A blank `Time_Slot` means the section was **not taught** that term (INDENG 290 #01 and #04 in 2026). These are excluded from the biddable set rather than treated as unscheduled-but-available; admitting them would assign students to a class that does not exist.

**●** `Prerequisite` is comma-separated and **conjunctive** — "INDENG 240, INDENG 241" means both are required, not either.

Additionally, conflicts are derived from meeting patterns rather than maintained by hand. Spring 2026 is genuinely conflict-free (the registrar staggered every elective), so Eq 4 is vacuous that term; Spring 2025 contains three real conflict pairs and is the term our conflict tests run against.
