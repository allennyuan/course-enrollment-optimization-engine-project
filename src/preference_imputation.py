"""
Section VII.2: Preference Imputation via Recommender Systems (ALS).

Trains implicit-feedback Alternating Least Squares (Hu, Koren & Volinsky,
2008) course latent factors on historical enrollment (which courses tend to
be taken by similar students), then "folds in" each current, only-partially
-ranked student using the courses they DID rank to estimate a latent vector
for them -- a standard cold-start technique. That vector predicts an
Implicit Potential Interest Score for every course they left blank.

Those imputed scores overwrite the blank W_i,c entries the MILP would
otherwise leave at 0, per the log's Eq. 1/objective.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

K = 15          # latent factors
REG = 5.0       # ALS regularization
ALPHA = 15.0    # implicit confidence scale
ITERS = 12

RANK_SCORE = {1: 100, 2: 80, 3: 60, 4: 40, 5: 20, 6: 10}
IMPUTED_MIN, IMPUTED_MAX = 5, 60   # imputed scores stay below an explicit Rank-2 (80)
LAZY_THRESHOLD = 3                 # students who revealed fewer than this many ranks get imputation


def build_interaction_matrix(historical_enrollment: pd.DataFrame, course_ids: list):
    student_ids = sorted(historical_enrollment["student_id"].unique())
    student_idx = {s: i for i, s in enumerate(student_ids)}
    course_idx = {c: i for i, c in enumerate(course_ids)}

    R = np.zeros((len(student_ids), len(course_ids)))
    rows = historical_enrollment["student_id"].map(student_idx).to_numpy()
    cols = historical_enrollment["course_id"].map(course_idx).to_numpy()
    R[rows, cols] = 1.0
    return R, student_idx, course_idx


def als_train(R: np.ndarray, k=K, reg=REG, alpha=ALPHA, iters=ITERS, seed=42):
    rng = np.random.default_rng(seed)
    m, n = R.shape
    C = 1.0 + alpha * R
    P = (R > 0).astype(float)
    X = 0.01 * rng.standard_normal((m, k))
    Y = 0.01 * rng.standard_normal((n, k))
    I_k = np.eye(k)

    for _ in range(iters):
        YtY = Y.T @ Y
        for u in range(m):
            cu_minus1 = C[u] - 1.0
            A = YtY + Y.T @ (Y * cu_minus1[:, None]) + reg * I_k
            b = Y.T @ (C[u] * P[u])
            X[u] = np.linalg.solve(A, b)

        XtX = X.T @ X
        for i in range(n):
            ci_minus1 = C[:, i] - 1.0
            A = XtX + X.T @ (X * ci_minus1[:, None]) + reg * I_k
            b = X.T @ (C[:, i] * P[:, i])
            Y[i] = np.linalg.solve(A, b)

    return X, Y


def fold_in_user(ranked_course_positions, ranks, Y, reg=REG, alpha=ALPHA):
    """Cold-start ALS user-update: estimate a latent vector for a student
    using only the courses they explicitly ranked."""
    Yk = Y[ranked_course_positions]
    weights = np.array([1.0 + alpha * max(1.0 - 0.15 * (r - 1), 0.3) for r in ranks])
    k = Y.shape[1]
    A = Yk.T @ (Yk * weights[:, None]) + reg * np.eye(k)
    b = Yk.T @ weights
    return np.linalg.solve(A, b)


def scale_scores(raw_scores: np.ndarray) -> np.ndarray:
    lo, hi = raw_scores.min(), raw_scores.max()
    if hi - lo < 1e-9:
        return np.full_like(raw_scores, (IMPUTED_MIN + IMPUTED_MAX) / 2)
    norm = (raw_scores - lo) / (hi - lo)
    return IMPUTED_MIN + norm * (IMPUTED_MAX - IMPUTED_MIN)


def build_full_preference_matrix(revealed_prefs: pd.DataFrame, courses: pd.DataFrame, Y: np.ndarray,
                                  course_idx: dict):
    course_ids = courses["course_id"].tolist()
    students = revealed_prefs["student_id"].unique().tolist()

    W = pd.DataFrame(0.0, index=students, columns=course_ids)
    W_explicit_only = pd.DataFrame(0.0, index=students, columns=course_ids)
    imputed_flags = pd.DataFrame(False, index=students, columns=course_ids)

    by_student = revealed_prefs.groupby("student_id")
    for student_id, rows in by_student:
        ranks = rows.set_index("course_id")["rank_given"].to_dict()
        for c, r in ranks.items():
            W.loc[student_id, c] = RANK_SCORE.get(r, 5)
            W_explicit_only.loc[student_id, c] = RANK_SCORE.get(r, 5)

        if len(ranks) < LAZY_THRESHOLD:
            positions = [course_idx[c] for c in ranks]
            x_u = fold_in_user(positions, list(ranks.values()), Y)
            raw = Y @ x_u
            scaled = scale_scores(raw)
            for c_id, score in zip(course_ids, scaled):
                if c_id not in ranks:
                    W.loc[student_id, c_id] = round(float(score), 1)
                    imputed_flags.loc[student_id, c_id] = True

    return W, W_explicit_only, imputed_flags


def evaluate_imputation(W: pd.DataFrame, imputed_flags: pd.DataFrame, true_prefs: pd.DataFrame):
    """Sanity check: among imputed (course, student) pairs, do higher
    imputed scores correspond to better hidden true_rank?"""
    pairs = []
    true_lookup = true_prefs.set_index(["student_id", "course_id"])["true_rank"]
    for student_id in imputed_flags.index:
        imputed_cols = imputed_flags.columns[imputed_flags.loc[student_id]]
        for c in imputed_cols:
            key = (student_id, c)
            if key in true_lookup.index:
                pairs.append((W.loc[student_id, c], true_lookup.loc[key]))

    if len(pairs) < 10:
        print("[preference_imputation] not enough overlap to evaluate")
        return None

    scores, true_ranks = zip(*pairs)
    corr, pval = spearmanr(scores, true_ranks)
    print(f"[preference_imputation] evaluated on {len(pairs)} imputed (student, course) pairs "
          f"with known hidden preference")
    print(f"[preference_imputation] Spearman(imputed_score, true_rank) = {corr:.3f} "
          f"(negative = higher score correctly predicts a better hidden rank), p={pval:.4g}")
    return corr


def main():
    courses = pd.read_csv(DATA_DIR / "courses.csv")
    historical_enrollment = pd.read_csv(DATA_DIR / "historical_enrollment.csv")
    revealed_prefs = pd.read_csv(DATA_DIR / "current_preferences_revealed.csv")
    true_prefs = pd.read_csv(DATA_DIR / "current_preferences_true.csv")

    course_ids = courses["course_id"].tolist()
    R, _, course_idx = build_interaction_matrix(historical_enrollment, course_ids)
    print(f"[preference_imputation] training ALS on {R.shape[0]} historical students x {R.shape[1]} courses")

    _, Y = als_train(R)

    W, W_explicit_only, imputed_flags = build_full_preference_matrix(revealed_prefs, courses, Y, course_idx)
    n_lazy = int((imputed_flags.sum(axis=1) > 0).sum())
    print(f"[preference_imputation] imputed scores for {n_lazy} students who revealed < {LAZY_THRESHOLD} ranks")

    evaluate_imputation(W, imputed_flags, true_prefs)

    W.to_csv(DATA_DIR / "full_preference_matrix.csv")
    W_explicit_only.to_csv(DATA_DIR / "explicit_preference_matrix.csv")
    imputed_flags.to_csv(DATA_DIR / "imputed_flags.csv")
    return W, W_explicit_only, imputed_flags


if __name__ == "__main__":
    main()
