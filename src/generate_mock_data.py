"""
Generates synthetic historical + current-semester enrollment data for the
IEOR Enrollment Management System Phase 2 (ML) prototype.

Historical data (5 academic years x 2 semesters) is used to train:
  - the XGBoost drop-rate model (drop_rate_model.py)
  - the ALS course latent factors for preference imputation (preference_imputation.py)

Current-semester data simulates the "lazy student" pain point: some students
only rank 1-2 courses, leaving the rest of their true preference (also
generated here, but kept hidden from downstream scripts) blank.
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RNG = np.random.default_rng(42)

N_COURSES = 36
N_HIST_SEMESTERS = 10  # 5 years x 2 semesters
HIST_STUDENTS_PER_SEM = 220
CURRENT_STUDENTS = 150
TIME_SLOTS = 6

N_TRACKS = 4                  # latent student archetypes, e.g. ML/Analytics, Ops, Finance, Supply Chain
TRACK_AFFINITY_BOOST = 12.0   # how much more a student favors courses in their own track


def build_courses():
    course_ids = [f"C{i:03d}" for i in range(N_COURSES)]
    units = RNG.choice([3, 4], size=N_COURSES, p=[0.4, 0.6])
    base_capacity = RNG.integers(20, 61, size=N_COURSES)
    time_slot = RNG.integers(0, TIME_SLOTS, size=N_COURSES)
    is_core = RNG.random(N_COURSES) < 0.3
    # a mild, bounded popularity weight per course drives baseline demand;
    # kept bounded (not heavy-tailed) so the track-affinity signal below
    # isn't swamped by a handful of runaway-popular courses
    popularity = RNG.uniform(0.4, 1.6, size=N_COURSES)
    # each course belongs primarily to one latent track (e.g. a subfield)
    # -- this is what gives collaborative filtering something real to learn:
    # students of a track disproportionately co-enroll in that track's courses
    track = RNG.integers(0, N_TRACKS, size=N_COURSES)

    courses = pd.DataFrame({
        "course_id": course_ids,
        "units": units,
        "base_capacity": base_capacity,
        "time_slot": time_slot,
        "is_core": is_core,
        "popularity_weight": popularity,
        "track": track,
    })
    return courses


def track_weighted_probs(courses: pd.DataFrame, student_track: int) -> np.ndarray:
    base = courses["popularity_weight"].to_numpy().copy()
    boost = np.where(courses["track"].to_numpy() == student_track, TRACK_AFFINITY_BOOST, 1.0)
    w = base * boost
    return w / w.sum()


def rank_picks_by_preference(picks: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """np.random.choice(..., replace=False) returns picks in arbitrary
    (sampling) order, not preference order. Re-sort the sampled courses by
    their own affinity weight (+ a little noise) so rank 1 really is the
    course this student likes most, matching how real ranked-choice ballots
    behave -- this is what makes 'rank_given' an informative feature/label."""
    noisy_strength = weights[picks] * RNG.uniform(0.85, 1.15, size=len(picks))
    order = np.argsort(-noisy_strength)
    return picks[order]


def true_drop_probability(popularity_ratio, avg_rank, units):
    """Ground-truth (hidden) drop-rate generating function used only to
    simulate data. XGBoost has to recover this relationship from features."""
    base = 0.22
    base -= 0.10 * np.clip(popularity_ratio, 0, 2) / 2   # oversubscribed courses -> fewer drops
    base += 0.04 * (avg_rank - 1) / 4                     # low-priority picks dropped more
    base += 0.015 * (units - 3)                           # heavier courses dropped slightly more
    noise = RNG.normal(0, 0.03, size=len(base))
    return np.clip(base + noise, 0.02, 0.6)


def simulate_semester_enrollment(courses, n_students, semester_label):
    """Simulate students expressing interest (ranked preferences), a simple
    capacity lottery to decide who actually enrolls, and drop outcomes."""
    n_courses = len(courses)

    records = []
    demand_counter = np.zeros(n_courses)
    rank_sum = np.zeros(n_courses)

    student_interest = {}
    student_tracks = RNG.integers(0, N_TRACKS, size=n_students)
    for s in range(n_students):
        student_id = f"{semester_label}_S{s:04d}"
        weights = track_weighted_probs(courses, student_tracks[s])
        n_interest = RNG.integers(4, 8)
        picks = RNG.choice(n_courses, size=n_interest, replace=False, p=weights)
        picks = rank_picks_by_preference(picks, weights)
        student_interest[student_id] = list(picks)
        for rank, c_idx in enumerate(picks, start=1):
            demand_counter[c_idx] += 1
            rank_sum[c_idx] += rank

    avg_rank = np.divide(rank_sum, demand_counter, out=np.full(n_courses, 3.0), where=demand_counter > 0)
    popularity_ratio = demand_counter / courses["base_capacity"].to_numpy()
    drop_prob = true_drop_probability(popularity_ratio, avg_rank, courses["units"].to_numpy())

    # Lottery: each course fills up to capacity from its interested students,
    # prioritizing lower (better) rank.
    enrolled_by_course = {i: [] for i in range(n_courses)}
    for student_id, picks in student_interest.items():
        for rank, c_idx in enumerate(picks, start=1):
            enrolled_by_course[c_idx].append((rank, student_id))

    for c_idx in range(n_courses):
        applicants = enrolled_by_course[c_idx]
        # lower rank number + a random tiebreaker wins the lottery
        applicants_sorted = sorted(applicants, key=lambda t: (t[0], RNG.random()))
        cap = courses["base_capacity"].iloc[c_idx]
        winners = applicants_sorted[:cap]
        for rank, student_id in winners:
            dropped = RNG.random() < drop_prob[c_idx]
            records.append({
                "semester": semester_label,
                "student_id": student_id,
                "course_id": courses["course_id"].iloc[c_idx],
                "rank_given": rank,
                "dropped": int(dropped),
            })

    enrollment_df = pd.DataFrame(records)

    course_stats = pd.DataFrame({
        "course_id": courses["course_id"],
        "demand": demand_counter,
        "avg_rank": avg_rank,
        "popularity_ratio": popularity_ratio,
    })
    return enrollment_df, course_stats


def build_current_semester(courses):
    """Current semester: students reveal only a partial ranking. ~40% are
    'lazy' and stop after rank 2. True hidden preferences are saved
    separately for evaluating the ALS imputation quality."""
    n_courses = len(courses)

    revealed_rows = []
    true_pref_rows = []
    student_tracks = RNG.integers(0, N_TRACKS, size=CURRENT_STUDENTS)
    for s in range(CURRENT_STUDENTS):
        student_id = f"CUR_S{s:04d}"
        weights = track_weighted_probs(courses, student_tracks[s])
        n_true = RNG.integers(4, 7)
        picks = RNG.choice(n_courses, size=n_true, replace=False, p=weights)
        picks = rank_picks_by_preference(picks, weights)
        is_lazy = RNG.random() < 0.4
        n_revealed = 2 if is_lazy else n_true
        for rank, c_idx in enumerate(picks, start=1):
            true_pref_rows.append({
                "student_id": student_id,
                "course_id": courses["course_id"].iloc[c_idx],
                "true_rank": rank,
            })
            if rank <= n_revealed:
                revealed_rows.append({
                    "student_id": student_id,
                    "course_id": courses["course_id"].iloc[c_idx],
                    "rank_given": rank,
                })

    revealed_df = pd.DataFrame(revealed_rows)
    true_pref_df = pd.DataFrame(true_pref_rows)
    return revealed_df, true_pref_df


def main():
    DATA_DIR.mkdir(exist_ok=True)
    courses = build_courses()
    courses.to_csv(DATA_DIR / "courses.csv", index=False)

    all_enrollment = []
    for yr in range(5):
        for sem in ["Fall", "Spring"]:
            label = f"Y{yr}_{sem}"
            enrollment_df, _ = simulate_semester_enrollment(courses, HIST_STUDENTS_PER_SEM, label)
            all_enrollment.append(enrollment_df)

    historical_enrollment = pd.concat(all_enrollment, ignore_index=True)
    historical_enrollment.to_csv(DATA_DIR / "historical_enrollment.csv", index=False)

    revealed_df, true_pref_df = build_current_semester(courses)
    revealed_df.to_csv(DATA_DIR / "current_preferences_revealed.csv", index=False)
    true_pref_df.to_csv(DATA_DIR / "current_preferences_true.csv", index=False)

    print(f"courses.csv: {len(courses)} courses")
    print(f"historical_enrollment.csv: {len(historical_enrollment)} rows across {N_HIST_SEMESTERS} semesters")
    print(f"current_preferences_revealed.csv: {len(revealed_df)} rows ({CURRENT_STUDENTS} students)")
    print(f"current_preferences_true.csv: {len(true_pref_df)} rows (holdout, not used by the pipeline)")


if __name__ == "__main__":
    main()
