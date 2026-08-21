# Course Enrollment Optimization Engine (CEOE)

This Course Enrollment Optimization Engine (CEOE) was collaboratively developed by Allen Yuan, Sharon Linzhi Wu, Madhumitha Chandrasekaran, and Annie Ziying Chen as Master of Analytics capstone project for UC Berkeley IEOR Department. The project was advised by and received the recommendation of Professor [Alper Atamturk](https://atamturk.ieor.berkeley.edu/) (Chair of UC Berkeley IEOR Department, and Chair of the INFORMS Optimization Society).

This repository is centered on one core business objective: Resolving structural enrollment inefficiencies—specifically "defensive gaming" and systemic liquidity shocks—by replacing legacy First-Come, First-Served (FCFS) mechanics with a strategy-proof hybrid mechanism.

The project bridges the gap between Machine Learning (ML) and Operations Research (OR). It is intentionally framed for data science, operations research, and business operations professionals, demonstrating how predictive modeling (XGBoost) and advanced optimization (MILP) can be deployed via a full-stack Python architecture to solve complex, real-world allocation constraints.

## Live Dashboard

Explore the interactive Two-Phase UI deployment here: https://ceoe-ui.vercel.app/

The engine features a dual-entry, full-stack interface built with Plotly Dash, featuring asynchronous separation to prevent server crashes during high-concurrency student bidding.
*   **Student Terminal:** Enables static elicitation of ordinal preferences with live prerequisite and conflict filtering.
*   **Admin Dashboard:** Allows administrators to execute global optimization and toggle operational policies (e.g., unit caps, course minimums) to instantly measure their impact.

## Repository Layout

*   `ceoe/milp_solver.py`: The core Python backend utilizing PuLP and the CBC branch-and-cut solver to execute the global assignment MILP.
*   `ceoe/app.py`: The enterprise-grade Plotly Dash application housing both the Student Terminal and the Administrative Dashboard.
*   `ceoe/store.py`: A SQLite-backed local database utilizing WAL mode to safely handle high-concurrency ballot submissions for static preference collection.
*   `src/run_pipeline.py`: End-to-end script that regenerates mock data, trains the ML models, and solves the MILP natively.
*   `src/drop_rate_model.py`: XGBoost regression model that predicts semester drop rates to output predictive capacity.
*   `src/preference_imputation.py`: Implicit-feedback ALS matrix factorization model to impute preferences for students submitting partial rankings.
*   `demo.py`: A headless Python script designed for rapid policy sensitivity sweeps and independent constraint verification without the UI.
*   `FORMULATION_BLOCK.md`: The mathematical justification and logical blueprint of the global optimization model.
*   `requirements.txt`: Local environment dependencies.

## Quick Start

```bash
# Install dependencies
python3 -m pip install -r requirements.txt

# Run the UI Prototype locally
python3 -m ceoe.app
# (Once running, navigate to http://127.0.0.1:8050 to interact with the system)

# Run the full ML & MILP Pipeline headless
cd src
python3 run_pipeline.py

# Run automated policy sweep and constraint verification
python3 demo.py
```

## Core Outputs & Architecture

*   **Mixed-Integer Linear Programming (MILP) Backend:** A Python-native optimization block using PuLP/CBC that translates standard Gale-Shapley stability conditions into mathematical inequalities to enforce real-world constraints like time conflicts and strict credit limits.
*   **Virtual Capacity Expansion:** An integrated XGBoost regressor dynamically predicts course-specific drop rates, mathematically expanding physical seat caps into optimized "Virtual Capacities" to eliminate end-of-term seat waste.
*   **Preference Imputation:** An ALS matrix factorization technique learns co-enrollment structures to recover strong preference signals (Spearman correlation ≈ -0.50) from partial rankings.
*   **Two-Phase State Architecture:** A single-page application built on Plotly Dash using pure Python state management (`dcc.Store`), handling static preference collection asynchronously with an autonomous "Smart Swap" conditional engine.
*   **Solver Diagnostics:** Delivers complete constraint verification proving 0 capacity violations, 0 prerequisite errors, and 100% adherence to major seat reservations, alongside reports documenting the transition to a Rawlsian "fairness" objective.

## Business Impact

*   **Eliminated Systemic Liquidity Shocks:** Successfully neutralized FCFS "defensive gaming" behavior where students hoarded low-demand safety classes strictly for risk-minimization.
*   **Computational & Operational Efficiency:** Restructured the minimum-load floor logic and eliminated dead variables, reducing the solver execution time for a 250-student cohort from 121 seconds down to just 0.49 seconds, enabling real-time dashboard analytics.
*   **AI-Enhanced Resource Utilization & Welfare:** ML-predicted drop rates safely increased assigned classroom seats from 670 to 695 without risking over-enrollment. These ML-enhanced inputs generated assignment scores 1–3% higher against students' true hidden preferences compared to the baseline.
*   **Algorithmic Fairness (Equity):** Re-engineered the standard utilitarian objective function to include a normalized, egalitarian fairness weight; this increased the worst-served student's satisfaction ratio from 58% to 73% at no measurable aggregate cost.
*   **Data-Driven Policy Correction:** Conducted automated sensitivity sweeps to prove that an administrative 4-course minimum under a 12-unit cap was arithmetically unsatisfiable, resulting in actionable, data-backed policy recommendations.