"""Headless walkthrough of the Section V backend — run without the Dash UI.

    python demo.py

Prints the solved 2026 assignment, verifies every Section IV constraint against
the returned solution, and runs the policy sensitivity sweep that motivated our
recommended Phase 1 parameters.
"""

from __future__ import annotations

from ceoe.cohort import generate_cohort
from ceoe.data_loader import load_catalog
from ceoe.milp_solver import SolverConfig, solve_enrollment

RULE = "-" * 78


def banner(text: str) -> None:
    print(f"\n{RULE}\n{text}\n{RULE}")


def verify(solution, catalog, students) -> list[str]:
    """Independently re-check the solution against the formulation."""
    by_sid = {student.sid: student for student in students}
    core_units = sum(catalog.units[code] for code in catalog.core)
    failures: list[str] = []

    for course in solution.courses:
        capacity = catalog.capacities[course.code]
        if capacity is not None and course.assigned > capacity:
            failures.append(f"Eq2 capacity: {course.code} {course.assigned} > {capacity}")
        reserved = catalog.quotas.get(course.code, 0)
        if capacity is not None:
            outside = course.assigned - course.manalytics_assigned
            if outside > capacity - reserved:
                failures.append(
                    f"Eq8 reservation: {course.code} {outside} non-MAnalytics "
                    f"> {capacity - reserved} unreserved seats"
                )

    conflicts = set(catalog.conflicts)
    for sid, assigned in solution.assignments.items():
        student = by_sid[sid]
        used = sum(catalog.units[code] for code in assigned)
        if used + core_units > 12:
            failures.append(f"Eq3 units: {sid} holds {used + core_units}u > 12u")
        for code in assigned:
            if not set(catalog.courses[code].prereqs) <= set(student.completed):
                failures.append(f"Eq6 prereq: {sid} assigned {code} without prerequisites")
            if code not in student.ranking:
                failures.append(f"Objective: {sid} assigned unranked {code}")
        for first in assigned:
            for second in assigned:
                if first < second and (first, second) in conflicts:
                    failures.append(f"Eq4 conflict: {sid} holds {first} and {second}")
    return failures


def main() -> None:
    catalog = load_catalog(2026)
    students = generate_cohort(catalog)

    banner(f"Catalog — {catalog.semester} {catalog.year}")
    print(f"Electives offered : {len(catalog.electives)}")
    print(f"Core (mandatory)  : {catalog.core}  "
          f"({sum(catalog.units[c] for c in catalog.core)}u of the 12u cap)")
    print(f"Conflict pairs    : {len(catalog.conflicts)}")
    for code, reason in catalog.skipped.items():
        print(f"  skipped {code}: {reason}")

    banner(f"Solving for {len(students)} students")
    solution = solve_enrollment(students, catalog, SolverConfig())
    for key, value in solution.summary().items():
        print(f"  {key:16s} {value}")
    for warning in solution.warnings:
        print(f"  ! {warning}")

    banner("Per-course outcome")
    header = f"{'course':16s}{'cap':>5s}{'asgn':>6s}{'fill':>7s}{'MAn':>5s}{'rsvd':>6s}{'unmet':>7s}"
    print(header)
    for course in solution.courses:
        fill = f"{course.fill_rate:.0%}" if course.fill_rate is not None else "—"
        print(f"{course.code:16s}{course.capacity:5d}{course.assigned:6d}{fill:>7s}"
              f"{course.manalytics_assigned:5d}{course.reserved:6d}{course.unmet_demand:7d}")

    banner("Constraint verification (independent re-check)")
    failures = verify(solution, catalog, students)
    if failures:
        for failure in failures[:20]:
            print(f"  FAIL {failure}")
        print(f"\n  {len(failures)} violation(s).")
    else:
        print("  All Section IV constraints hold on the returned assignment.")

    banner("Policy sensitivity — minimum course load")
    print("The log's draft pairs a 4-course floor with a 12-unit cap. With the")
    print("mandatory 3-unit core that leaves 9 elective units, so a 4th course")
    print("cannot fit for anyone. The sweep shows where the floor stops binding:\n")
    print(f"  {'floor':>6s}{'avg load':>10s}{'% at floor':>12s}{'short':>8s}{'unreachable':>13s}")
    for floor in range(0, 5):
        result = solve_enrollment(students, catalog, SolverConfig(min_courses=floor))
        summary = result.summary()
        print(f"  {floor:6d}{summary['avg_courses']:10.2f}{summary['pct_full_load']:11.1f}%"
              f"{len(result.load_shortfalls):8d}{len(result.unreachable_floor):13d}")

    banner("Policy sensitivity — Phase 1 unit cap")
    print(f"  {'cap':>5s}{'avg load':>10s}{'avg units':>11s}{'1st choice':>12s}{'seats':>7s}")
    for cap in (9, 12, 15, 18):
        result = solve_enrollment(students, catalog, SolverConfig(max_units=cap))
        summary = result.summary()
        print(f"  {cap:5d}{summary['avg_courses']:10.2f}{summary['avg_units']:11.2f}"
              f"{summary['pct_top_choice']:11.1f}%{summary['seats_used']:7d}")


if __name__ == "__main__":
    main()
