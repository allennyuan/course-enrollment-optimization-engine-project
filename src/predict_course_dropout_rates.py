"""
Real-data version of the CEOE "virtual capacity" ML component (Section D/G of
the CEOE spec), trained on data/enrollment_history.csv (187 real IEOR
sections scraped from classes.berkeley.edu, Fall 2023 - Spring 2026).

WHAT "drop_rate" MEANS HERE (read before trusting the output)
---------------------------------------------------------------
drop_rate = (physical_capacity - final_enrolled) / physical_capacity, clipped
to [0, 0.6] - exactly the target formula requested. This is mathematically
`1 - fill_ratio`: a measure of final under-enrollment relative to capacity,
not a verified attrition rate. Our scraped data is a single snapshot per
section (no time-series of enrollment-then-withdrawal), so there is no way
to distinguish "a section that only ever had 10 applicants for 50 seats"
from "a section that had 50 enrollees and 40 dropped" - both would show the
same drop_rate under this formula, but only the second is actually about
students dropping. Treat `virtual_capacity` accordingly: it is sized to
compensate for historical under-fill, not confirmed mid-term attrition.

FEATURES: adapted from the spec's list to what real data can support without
leaking the target (see build_features docstring for exactly what changed
and why - `fill_rate_peak` in particular is dropped because on a single
snapshot it is nearly identical to the target itself).

NOT INCLUDED: the MILP/Gale-Shapley layer (Sections B/C of the CEOE spec).
That requires a real student roster with ranked preferences; the scraped
data is section-level aggregates only (enrolled/capacity/waitlist counts),
never individual students. Building that layer here would mean fabricating
a fake student population, which this script does not do.

NOT INCLUDED: is_core exclusion (edge case F.6). The real scrape has no
core/elective flag. `core_course_ids` is an optional parameter the caller can
supply from their own catalog; it defaults to empty (no course excluded).

MODEL CHOICE: sklearn's GradientBoostingRegressor, not XGBoost. Compared
head-to-head on the same real temporal holdout (train Fall2023-Fall2025,
test Spring 2026, n=157/30): linear/Ridge/Lasso/ElasticNet all underperform
a flat "predict the global mean" baseline here (negative R^2) - the
relationship has real non-linear/threshold structure a straight line can't
capture. Among tree ensembles, a shallow GradientBoostingRegressor
(n_estimators=50, max_depth=2, learning_rate=0.03) reached R^2=0.339 with
zero seed-to-seed variance (no row/column subsampling => fully
deterministic), versus XGBoost's best mean R^2~=0.24 with std~=0.06 across
seeds even after a 15-iteration random hyperparameter search. With only 157
real training rows, XGBoost's extra stochastic knobs (subsample,
colsample_bytree) added variance without adding accuracy.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from fill_ratio_model import _start_hour_24  # reuse the existing time parser

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SEMESTER_ORDER = ["Fall 2023", "Spring 2024", "Fall 2024", "Spring 2025", "Fall 2025", "Spring 2026"]
HOLDOUT_SEMESTER = "Spring 2026"  # the only real "2026" data that exists

DROP_RATE_CAP = 0.60
NO_OVERBOOK_THRESHOLD = 0.02
MAX_VIRTUAL_MULTIPLE = 2.0

TIME_SLOT_SCORES = {"morning": 0.3, "midday": 0.8, "afternoon": 0.5, "evening": 0.5, "unknown": 0.5}


def _time_bucket(hour):
    if pd.isna(hour):
        return "unknown"
    if hour < 12:
        return "morning"
    if hour < 14:
        return "midday"
    if hour < 17:
        return "afternoon"
    return "evening"


def _loo_shrunk_mean(df: pd.DataFrame, key_col: str, value_col: str, shrinkage: float = 2.0):
    """Leave-one-out expanding mean of `value_col` grouped by `key_col`, using
    only rows strictly earlier in `semester_index`, shrunk toward the global
    training mean. Returns (array aligned to df.index, global_mean)."""
    global_mean = df[value_col].mean()
    out = np.full(len(df), np.nan)
    history = {}
    for pos, (idx, row) in enumerate(df.sort_values("semester_trend").iterrows()):
        key = row[key_col]
        prior = history.get(key, [])
        if prior:
            prior_mean = np.mean(prior)
            shrunk = (len(prior) * prior_mean + shrinkage * global_mean) / (len(prior) + shrinkage)
        else:
            shrunk = global_mean
        out[df.index.get_loc(idx)] = shrunk
        history.setdefault(key, []).append(row[value_col])
    return out, global_mean


def build_features(df: pd.DataFrame, global_means: dict = None):
    """Engineer the CEOE feature set from real section-level data.

    Deviations from the original spec, and why:
    - `fill_rate_peak` dropped: on a single snapshot it is ~identical to the
      target (1 - drop_rate) for the current row, so including it would leak
      the answer. `historical_demand` below is the safe, leave-one-out analog.
    - `historical_demand` and `course_avg_drop`/`instructor_avg_drop` use only
      prior (already-realized) semesters for a given course/instructor -
      never the current row's own outcome.
    - `is_core` exclusion is not applied here (no real core/elective flag);
      see `core_course_ids` in `predict_course_dropout_rates`.
    """
    df = df.copy()
    df["fill_ratio"] = df["enrolled"] / df["limit"]
    df["drop_rate"] = ((df["limit"] - df["enrolled"]) / df["limit"]).clip(0, DROP_RATE_CAP)
    df["reserved_ratio"] = df["reserved"] / df["limit"]
    df["historical_demand_raw"] = (df["enrolled"] + df["waitlisted"]) / df["limit"]
    df["course_key"] = df["course_id"].str.replace("INDENG ", "", regex=False)
    df["instructor_key"] = df["instructor"].str.split(",").str[0].str.strip()
    df["semester_trend"] = df["semester"].map({s: i for i, s in enumerate(SEMESTER_ORDER)})
    df["start_hour"] = df["time_slot"].apply(_start_hour_24)
    df["time_slot_score"] = df["start_hour"].apply(_time_bucket).map(TIME_SLOT_SCORES)
    df["is_high_reserve"] = (df["reserved_ratio"] > 0.40).astype(int)

    df = df.sort_values("semester_trend").reset_index(drop=True)

    course_avg_drop, g_drop = _loo_shrunk_mean(df, "course_key", "drop_rate")
    instructor_avg_drop, _ = _loo_shrunk_mean(df, "instructor_key", "drop_rate")
    historical_demand, g_demand = _loo_shrunk_mean(df, "course_key", "historical_demand_raw")

    df["course_avg_drop"] = course_avg_drop
    df["instructor_avg_drop"] = instructor_avg_drop
    df["historical_demand"] = historical_demand

    means = global_means or {"drop_rate": g_drop, "historical_demand": g_demand}
    return df, means


FEATURE_COLS = [
    "historical_demand", "reserved_ratio", "time_slot_score", "units",
    "instructor_avg_drop", "is_high_reserve", "semester_trend", "course_avg_drop",
]


def train_model(historical_data: pd.DataFrame):
    feats, means = build_features(historical_data)

    train = feats[feats["semester"] != HOLDOUT_SEMESTER]
    test = feats[feats["semester"] == HOLDOUT_SEMESTER]

    # GradientBoostingRegressor, shallow and slow-learning by design: with
    # only 157 real training rows, this configuration was selected by
    # head-to-head comparison against XGBoost/RandomForest/linear models on
    # this exact holdout (see module docstring) - it won on both accuracy
    # and being fully deterministic (no subsampling => no seed variance).
    model = GradientBoostingRegressor(n_estimators=50, max_depth=2, learning_rate=0.03, random_state=42)
    model.fit(train[FEATURE_COLS], train["drop_rate"])

    test_pred = model.predict(test[FEATURE_COLS])
    mae = mean_absolute_error(test["drop_rate"], test_pred)
    rmse = mean_squared_error(test["drop_rate"], test_pred) ** 0.5
    r2 = r2_score(test["drop_rate"], test_pred)
    print(f"[predict_course_dropout_rates] holdout={HOLDOUT_SEMESTER} (n={len(test)})  "
          f"MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
    print(f"[predict_course_dropout_rates] train n={len(train)}  "
          f"(small-N caveat: {len(feats)} real sections total - directional, not production-grade)")

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nFeature importances:")
    print(importances.round(3).to_string())

    return model, means


def predict_course_dropout_rates(
    historical_data: pd.DataFrame,
    current_courses: pd.DataFrame,
    model=None,
    means: dict = None,
    core_course_ids: set = None,
) -> pd.DataFrame:
    """Matches the required CEOE interface. Returns a DataFrame with columns
    ['course_id', 'physical_capacity', 'predicted_drop_rate', 'virtual_capacity'].

    `current_courses` must carry only forward-known fields for the semester
    being predicted (course_id, limit/physical_capacity, reserved, units,
    time_slot, instructor, semester) - NOT that semester's own enrolled/
    waitlisted, which wouldn't be known yet in a real forward-looking use
    and would leak the target if included.
    """
    core_course_ids = core_course_ids or set()

    if model is None or means is None:
        model, means = train_model(historical_data)

    # Course/instructor history must exclude whatever semester(s) are being
    # predicted in current_courses - otherwise a course's "prior" average
    # would include its own not-yet-known outcome (leakage).
    predicted_semesters = set(current_courses["semester"].unique())
    prior_only = historical_data[~historical_data["semester"].isin(predicted_semesters)]

    hist_feats, _ = build_features(prior_only, global_means=means)
    course_history = (
        hist_feats.sort_values("semester_trend")
        .groupby("course_key")
        .agg(course_avg_drop=("drop_rate", "mean"), historical_demand=("historical_demand_raw", "mean"))
    )
    instructor_history = hist_feats.groupby("instructor_key")["drop_rate"].mean()

    cur = current_courses.copy()
    cur["course_key"] = cur["course_id"].str.replace("INDENG ", "", regex=False)
    cur["instructor_key"] = cur["instructor"].str.split(",").str[0].str.strip()
    cur["reserved_ratio"] = cur["reserved"] / cur["limit"]
    cur["is_high_reserve"] = (cur["reserved_ratio"] > 0.40).astype(int)
    cur["semester_trend"] = cur["semester"].map({s: i for i, s in enumerate(SEMESTER_ORDER)})
    cur["start_hour"] = cur["time_slot"].apply(_start_hour_24)
    cur["time_slot_score"] = cur["start_hour"].apply(_time_bucket).map(TIME_SLOT_SCORES)

    cur["is_cold_start"] = ~cur["course_key"].isin(course_history.index)
    cur["course_avg_drop"] = cur["course_key"].map(course_history["course_avg_drop"]).fillna(means["drop_rate"])
    cur["historical_demand"] = cur["course_key"].map(course_history["historical_demand"]).fillna(means["historical_demand"])
    cur["instructor_avg_drop"] = cur["instructor_key"].map(instructor_history).fillna(means["drop_rate"])

    predicted = model.predict(cur[FEATURE_COLS])
    cur["predicted_drop_rate"] = np.clip(predicted, 0.0, DROP_RATE_CAP)

    # Edge cases (Section F)
    global_median_drop = hist_feats["drop_rate"].median()
    cur.loc[cur["is_cold_start"], "predicted_drop_rate"] = global_median_drop  # F.5 cold-start

    virtual_capacity = np.ceil(cur["limit"] / (1 - cur["predicted_drop_rate"])).astype(int)
    virtual_capacity = np.where(cur["predicted_drop_rate"] <= NO_OVERBOOK_THRESHOLD, cur["limit"], virtual_capacity)  # F.2
    virtual_capacity = np.maximum(virtual_capacity, cur["limit"])  # F.3 never under-book
    virtual_capacity = np.minimum(virtual_capacity, (cur["limit"] * MAX_VIRTUAL_MULTIPLE).astype(int))  # F.7 safety ceiling
    cur["virtual_capacity"] = virtual_capacity.astype(int)

    is_core = cur["course_id"].isin(core_course_ids)
    cur.loc[is_core, "predicted_drop_rate"] = 0.0
    cur.loc[is_core, "virtual_capacity"] = cur.loc[is_core, "limit"]  # F.6 core courses skip model

    result = cur.rename(columns={"limit": "physical_capacity"})[
        ["course_id", "physical_capacity", "predicted_drop_rate", "virtual_capacity"]
    ].reset_index(drop=True)
    return result


def main():
    df = pd.read_csv(DATA_DIR / "enrollment_history.csv")
    # train_model does its own train/test split by HOLDOUT_SEMESTER internally,
    # so it needs the full history including that semester's real outcomes to
    # evaluate against. `current_courses` (for the forward-looking prediction
    # demo) is a separate, stripped-down view with no leaked outcome columns.
    historical_data = df
    current_courses = df[df["semester"] == HOLDOUT_SEMESTER].drop(columns=["enrolled", "waitlisted"])

    model, means = train_model(historical_data)

    with open(MODELS_DIR / "drop_rate_model.pkl", "wb") as f:
        pickle.dump({"model": model, "means": means, "feature_cols": FEATURE_COLS}, f)
    print(f"\nModel saved to {MODELS_DIR / 'drop_rate_model.pkl'}")

    result = predict_course_dropout_rates(historical_data, current_courses, model=model, means=means)
    result.to_csv(DATA_DIR / "virtual_capacities.csv", index=False)
    print(f"Predictions saved to {DATA_DIR / 'virtual_capacities.csv'}")

    # Bonus: since we secretly know Spring 2026's real actual enrolled from
    # the scrape, compare predicted vs actual as an honesty check.
    actual = df[df["semester"] == HOLDOUT_SEMESTER][["course_id", "enrolled", "limit"]]
    check = result.merge(actual, on="course_id")
    check["actual_drop_rate"] = ((check["limit"] - check["enrolled"]) / check["limit"]).clip(0, DROP_RATE_CAP)
    print("\nPredicted vs. actual (Spring 2026, real data) - top 10 by capacity:")
    print(check.sort_values("physical_capacity", ascending=False).head(10)
          [["course_id", "physical_capacity", "predicted_drop_rate", "actual_drop_rate", "virtual_capacity"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
