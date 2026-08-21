"""
Section IV/V of the log: the MILP core (PuLP/CBC), adapted to consume the
two ML outputs instead of raw physical capacity / partial rankings:

  - capacities[c]   <- Predictive Virtual Capacity from drop_rate_model.py
  - preferences[i][c] <- full (explicit + ALS-imputed) W_i,c from
                          preference_imputation.py

Constraints kept from the log: seat capacity, Phase-1 12-unit cap, time
conflicts, and a minimum course load. Prerequisites/co-requisites/major
quotas from the log are omitted here since this prototype's mock data
doesn't model them -- they slot into the same `model +=` pattern.
"""
import pulp
import pandas as pd
from pathlib import Path
from itertools import combinations

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MIN_COURSE_LOAD = 3   # log describes Phase 1 as "approx. 3 to 4 courses" under the 12-unit cap
TRUE_RANK_SCORE = {1: 100, 2: 80, 3: 60, 4: 40, 5: 20, 6: 10}


def solve_enrollment_milp(preferences: dict, capacities: dict, units: dict, conflicts: list,
                           unit_cap: int = 12, min_load: int = MIN_COURSE_LOAD, time_limit: int = 120):
    students = list(preferences.keys())
    courses = list(capacities.keys())

    model = pulp.LpProblem("IEOR_Enrollment_Optimization", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("assign", ((i, c) for i in students for c in courses), cat=pulp.LpBinary)

    # Eq(1): maximize total weighted preference satisfaction
    model += pulp.lpSum(preferences[i].get(c, 0) * x[i, c] for i in students for c in courses), "Welfare"

    # Eq(2): predictive virtual capacity per course
    for c in courses:
        model += pulp.lpSum(x[i, c] for i in students) <= capacities[c], f"Capacity_{c}"

    # Eq(3): Phase 1 unit cap
    for i in students:
        model += pulp.lpSum(units[c] * x[i, c] for c in courses) <= unit_cap, f"UnitCap_{i}"

    # Eq(4): time conflicts
    for i in students:
        for idx, (c1, c2) in enumerate(conflicts):
            model += x[i, c1] + x[i, c2] <= 1, f"Conflict_{i}_{idx}"

    # Eq(5): minimum course load
    for i in students:
        model += pulp.lpSum(x[i, c] for c in courses) >= min_load, f"MinLoad_{i}"

    model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    status = pulp.LpStatus[model.status]

    assignments = {}
    if status in ("Optimal", "Not Solved", "Feasible"):
        for i in students:
            assignments[i] = [c for c in courses if pulp.value(x[i, c]) == 1]

    return status, pulp.value(model.objective), assignments


def build_conflicts(courses: pd.DataFrame):
    conflicts = []
    for _, group in courses.groupby("time_slot"):
        ids = group["course_id"].tolist()
        conflicts.extend(combinations(ids, 2))
    return conflicts


def load_inputs():
    courses = pd.read_csv(DATA_DIR / "courses.csv")
    predictive_capacity = pd.read_csv(DATA_DIR / "predictive_capacity.csv")
    full_prefs = pd.read_csv(DATA_DIR / "full_preference_matrix.csv", index_col=0)
    explicit_prefs = pd.read_csv(DATA_DIR / "explicit_preference_matrix.csv", index_col=0)

    units = dict(zip(courses["course_id"], courses["units"]))
    conflicts = build_conflicts(courses)

    capacities_ml = dict(zip(predictive_capacity["course_id"], predictive_capacity["predictive_capacity"]))
    capacities_baseline = dict(zip(courses["course_id"], courses["base_capacity"]))

    preferences_ml = {i: full_prefs.loc[i].to_dict() for i in full_prefs.index}
    preferences_baseline = {i: explicit_prefs.loc[i].to_dict() for i in explicit_prefs.index}

    return preferences_ml, preferences_baseline, capacities_ml, capacities_baseline, units, conflicts


def evaluate_true_welfare(assignments: dict, true_prefs: pd.DataFrame):
    """Score an assignment against the students' HIDDEN true preferences
    (never seen by the ML pipeline or the solver) -- an honest, apples-to-
    apples check of whether ML-driven assignments make students better off
    in reality, independent of which internal W matrix produced them."""
    true_lookup = true_prefs.set_index(["student_id", "course_id"])["true_rank"]
    total_score = 0.0
    matched = 0
    total_assigned = 0
    for student_id, assigned_courses in assignments.items():
        for c in assigned_courses:
            total_assigned += 1
            key = (student_id, c)
            if key in true_lookup.index:
                total_score += TRUE_RANK_SCORE.get(int(true_lookup.loc[key]), 5)
                matched += 1
    hit_rate = matched / total_assigned if total_assigned else 0.0
    return total_score, hit_rate, total_assigned


def main():
    preferences_ml, preferences_baseline, capacities_ml, capacities_baseline, units, conflicts = load_inputs()

    print("Solving with ML-enhanced inputs (predictive capacity + ALS-imputed preferences)...")
    status_ml, obj_ml, assign_ml = solve_enrollment_milp(preferences_ml, capacities_ml, units, conflicts)
    print(f"  status={status_ml}  objective(social welfare)={obj_ml:.1f}")

    print("Solving baseline (physical capacity, explicit-only preferences -- unranked courses score 0)...")
    status_base, obj_base, assign_base = solve_enrollment_milp(preferences_baseline, capacities_baseline, units, conflicts)
    print(f"  status={status_base}  objective(social welfare)={obj_base:.1f}")

    true_prefs = pd.read_csv(DATA_DIR / "current_preferences_true.csv")
    ml_true_score, ml_hit_rate, ml_n = evaluate_true_welfare(assign_ml, true_prefs)
    base_true_score, base_hit_rate, base_n = evaluate_true_welfare(assign_base, true_prefs)

    print("\nScored against students' HIDDEN true preferences (not seen by the ML pipeline):")
    print(f"  ML-enhanced : true-preference score={ml_true_score:.0f}  "
          f"hit-rate={ml_hit_rate:.1%} ({ml_n} seats assigned)")
    print(f"  Baseline    : true-preference score={base_true_score:.0f}  "
          f"hit-rate={base_hit_rate:.1%} ({base_n} seats assigned)")
    if base_true_score:
        lift = (ml_true_score - base_true_score) / base_true_score * 100
        print(f"  ML-enhanced true-welfare lift over baseline: {lift:+.1f}%")

    return assign_ml, assign_base


if __name__ == "__main__":
    main()
