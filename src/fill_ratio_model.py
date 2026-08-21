"""
Real-data capacity-planning model for IEOR sections (data/enrollment_history.csv:
187 real sections scraped from classes.berkeley.edu, Fall 2023 - Spring 2026).

Why this predicts fill_ratio instead of a "drop rate":
the scraped data is a single snapshot per section (final enrolled/waitlisted/
capacity counts), not a time-series of who enrolled and later dropped. There
is no ground-truth drop event in this dataset, so a `drop_rate` target and the
`virtual_capacity = cap / (1 - drop_rate)` overbooking formula from the
synthetic pipeline (see drop_rate_model.py) can't be honestly reconstructed
here - doing so would fabricate a number this data doesn't measure.

What real data *does* support: predicting how full a section will end up
(fill_ratio = enrolled / capacity) from features known before/at the start of
registration (reserved_ratio, units, course track record, time slot), to
flag sections at risk of chronic under- or over-subscription for capacity
right-sizing - a different, honestly-scoped decision than overbooking.

This also does not build the MILP/Gale-Shapley layer described alongside the
original request: that requires per-student ranked preferences and a real
student roster, neither of which exist in this scraped, section-level-only
dataset.
"""
import re

import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEMESTER_ORDER = ["Fall 2023", "Spring 2024", "Fall 2024", "Spring 2025", "Fall 2025", "Spring 2026"]
HOLDOUT_SEMESTER = "Spring 2026"

START_HOUR_RE = re.compile(r"(\d{1,2}):\d{2}\s*(am|pm)", re.IGNORECASE)


def _start_hour_24(time_slot: str):
    if not isinstance(time_slot, str) or not time_slot:
        return np.nan
    m = START_HOUR_RE.search(time_slot)
    if not m:
        return np.nan
    hour = int(m.group(1)) % 12
    if m.group(2).lower() == "pm":
        hour += 12
    return hour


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


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fill_ratio"] = df["enrolled"] / df["limit"]
    df["reserved_ratio"] = df["reserved"] / df["limit"]
    df["course_num"] = df["course_id"].str.replace("INDENG ", "", regex=False)
    df["semester_index"] = df["semester"].map({s: i for i, s in enumerate(SEMESTER_ORDER)})
    df["start_hour"] = df["time_slot"].apply(_start_hour_24)
    df["time_bucket"] = df["start_hour"].apply(_time_bucket)

    df = df.sort_values("semester_index").reset_index(drop=True)
    global_mean_fill = df["fill_ratio"].mean()

    # Leave-one-out expanding mean of a course's own fill_ratio history, using
    # only offerings strictly before the current semester (no future leakage).
    # Shrunk toward the global mean for courses with few/no prior offerings.
    course_avg_fill = np.full(len(df), np.nan)
    n_prior = np.zeros(len(df), dtype=int)
    history = {}
    for i, row in df.iterrows():
        prior = history.get(row["course_num"], [])
        n_prior[i] = len(prior)
        if prior:
            k = 2.0  # shrinkage strength
            prior_mean = np.mean(prior)
            course_avg_fill[i] = (len(prior) * prior_mean + k * global_mean_fill) / (len(prior) + k)
        else:
            course_avg_fill[i] = global_mean_fill
        history.setdefault(row["course_num"], []).append(row["fill_ratio"])

    df["course_avg_fill_prior"] = course_avg_fill
    df["n_prior_offerings"] = n_prior

    df = pd.get_dummies(df, columns=["time_bucket"], prefix="tb")
    return df


FEATURE_COLS = [
    "reserved_ratio", "units", "semester_index",
    "course_avg_fill_prior", "n_prior_offerings",
    "tb_morning", "tb_midday", "tb_afternoon", "tb_evening", "tb_unknown",
]


def train_and_predict(df: pd.DataFrame):
    feats = build_features(df)
    for col in FEATURE_COLS:
        if col not in feats.columns:
            feats[col] = 0

    train = feats[feats["semester"] != HOLDOUT_SEMESTER]
    test = feats[feats["semester"] == HOLDOUT_SEMESTER]

    model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
    )
    model.fit(train[FEATURE_COLS], train["fill_ratio"])

    test_pred = model.predict(test[FEATURE_COLS])
    mae = mean_absolute_error(test["fill_ratio"], test_pred)
    rmse = mean_squared_error(test["fill_ratio"], test_pred) ** 0.5
    r2 = r2_score(test["fill_ratio"], test_pred)
    print(f"[fill_ratio_model] holdout={HOLDOUT_SEMESTER} (n={len(test)})  "
          f"MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
    print(f"[fill_ratio_model] train n={len(train)}  (small-N caveat: results are "
          f"directional, not production-grade with only {len(feats)} total real sections)")

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nFeature importances:")
    print(importances.round(3).to_string())

    feats["predicted_fill_ratio"] = model.predict(feats[FEATURE_COLS])
    feats["predicted_enrolled"] = np.round(feats["predicted_fill_ratio"] * feats["limit"]).astype(int)
    # Right-sized capacity recommendation: cover predicted demand plus a small
    # buffer, never below what's already reserved, never below actual enrolled.
    feats["recommended_capacity"] = np.maximum.reduce([
        np.ceil(feats["predicted_enrolled"] * 1.05).astype(int),
        feats["reserved"].to_numpy(),
        feats["enrolled"].to_numpy(),
    ])

    result = feats[[
        "course_id", "semester", "limit", "enrolled", "reserved",
        "fill_ratio", "predicted_fill_ratio", "recommended_capacity",
    ]].rename(columns={"limit": "physical_capacity"})
    return model, result


def main():
    df = pd.read_csv(DATA_DIR / "enrollment_history.csv")
    _, result = train_and_predict(df)
    result.to_csv(DATA_DIR / "fill_ratio_predictions.csv", index=False)

    print("\nSections most over-provisioned (predicted fill well below capacity):")
    print(result.sort_values("predicted_fill_ratio").head(10).round(3).to_string(index=False))

    print("\nSections most at risk of being under-capacity (predicted fill near/over 1.0):")
    print(result.sort_values("predicted_fill_ratio", ascending=False).head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
