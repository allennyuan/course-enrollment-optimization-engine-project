"""
End-to-end Phase 2 pipeline: mock data -> XGBoost drop-rate prediction ->
ALS preference imputation -> MILP solve, with a before/after comparison
against the naive baseline (physical capacity, no imputation).

Run: python3 src/run_pipeline.py
"""
import generate_mock_data
import drop_rate_model
import preference_imputation
import milp_solver


def main():
    print("=" * 70)
    print("STEP 1/4: generating mock historical + current-semester data")
    print("=" * 70)
    generate_mock_data.main()

    print("\n" + "=" * 70)
    print("STEP 2/4: XGBoost drop-rate model -> predictive virtual capacity")
    print("=" * 70)
    drop_rate_model.main()

    print("\n" + "=" * 70)
    print("STEP 3/4: ALS preference imputation")
    print("=" * 70)
    preference_imputation.main()

    print("\n" + "=" * 70)
    print("STEP 4/4: MILP solve (ML-enhanced vs. baseline)")
    print("=" * 70)
    milp_solver.main()


if __name__ == "__main__":
    main()
