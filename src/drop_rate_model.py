"""
Section VII.1: Smart Over-booking via Supervised Regression (XGBoost).

Trains a drop-rate regressor on historical course-semester outcomes, then
predicts a drop rate for the current semester's courses and converts each
course's physical capacity into a Predictive Virtual Capacity:

    Cap'_c = Cap_c / (1 - P_drop_c)

Cap'_c is what Equation (2) of the MILP should use instead of the raw
physical seat count, so Phase 1 issues enough offers to backfill the ~15%
of seats that historically open up during Add/Drop.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_course_semester_features(historical_enrollment: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw enrollment rows into one row per (semester, course) with
    the features XGBoost will train on and the label it will predict."""
    grp = historical_enrollment.groupby(["semester", "course_id"])
    agg = grp.agg(
        enrolled=("student_id", "count"),
        dropped=("dropped", "sum"),
        avg_rank_given=("rank_given", "mean"),
    ).reset_index()
    agg["drop_rate"] = agg["dropped"] / agg["enrolled"]

    agg = agg.merge(courses, on="course_id", how="left")
    agg["popularity_ratio"] = agg["enrolled"] / agg["base_capacity"]
    agg["is_core"] = agg["is_core"].astype(int)
    return agg


def current_semester_features(revealed_prefs: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    """Same feature schema, but demand/avg-rank come from the *declared*
    current-semester rankings (real enrollment doesn't exist yet -- the ML
    step runs before the MILP)."""
    demand = revealed_prefs.groupby("course_id").agg(
        enrolled=("student_id", "count"),
        avg_rank_given=("rank_given", "mean"),
    ).reset_index()

    feats = courses.merge(demand, on="course_id", how="left")
    feats["enrolled"] = feats["enrolled"].fillna(0)
    feats["avg_rank_given"] = feats["avg_rank_given"].fillna(3.0)
    feats["popularity_ratio"] = feats["enrolled"] / feats["base_capacity"]
    feats["is_core"] = feats["is_core"].astype(int)
    return feats


FEATURE_COLS = ["units", "base_capacity", "is_core", "popularity_ratio", "avg_rank_given"]


def train_and_predict(historical_enrollment: pd.DataFrame, courses: pd.DataFrame,
                       revealed_prefs: pd.DataFrame, holdout_semester: str = "Y4_Spring"):
    hist_feats = build_course_semester_features(historical_enrollment, courses)

    train = hist_feats[hist_feats["semester"] != holdout_semester]
    test = hist_feats[hist_feats["semester"] == holdout_semester]

    model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
    )
    model.fit(train[FEATURE_COLS], train["drop_rate"])

    test_pred = model.predict(test[FEATURE_COLS])
    mae = mean_absolute_error(test["drop_rate"], test_pred)
    rmse = mean_squared_error(test["drop_rate"], test_pred) ** 0.5
    print(f"[drop_rate_model] holdout={holdout_semester}  MAE={mae:.4f}  RMSE={rmse:.4f}")

    cur_feats = current_semester_features(revealed_prefs, courses)
    cur_feats["predicted_drop_rate"] = np.clip(model.predict(cur_feats[FEATURE_COLS]), 0.02, 0.6)
    cur_feats["predictive_capacity"] = np.round(
        cur_feats["base_capacity"] / (1 - cur_feats["predicted_drop_rate"])
    ).astype(int)

    result = cur_feats[["course_id", "base_capacity", "predicted_drop_rate", "predictive_capacity"]]
    return model, result


def main():
    courses = pd.read_csv(DATA_DIR / "courses.csv")
    historical_enrollment = pd.read_csv(DATA_DIR / "historical_enrollment.csv")
    revealed_prefs = pd.read_csv(DATA_DIR / "current_preferences_revealed.csv")

    _, result = train_and_predict(historical_enrollment, courses, revealed_prefs)
    result.to_csv(DATA_DIR / "predictive_capacity.csv", index=False)

    added_seats = (result["predictive_capacity"] - result["base_capacity"]).sum()
    print(result.sort_values("predicted_drop_rate", ascending=False).head(10).to_string(index=False))
    print(f"\nTotal extra Phase-1 offers issued across all courses: {added_seats}")


if __name__ == "__main__":
    main()
