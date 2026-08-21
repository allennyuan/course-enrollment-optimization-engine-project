"""
Exploratory Data Analysis on real UC Berkeley IEOR enrollment data
(data/enrollment_history.csv: 187 sections scraped from classes.berkeley.edu,
Fall 2023 - Spring 2026).

Mirrors the role the original synthetic-data EDA played (Week 1 log:
reserved_ratio/drop_rate r=0.78, OLS drop_rate = 0.12 + 0.68*reserved_ratio,
R^2=0.61) - establish foundational statistical facts before the ML layer -
but adapted to what a single scraped snapshot actually supports. There's no
time-series of drops during Add/Drop here, so drop_rate itself isn't
computable; `reserved_ratio` (reserved seats / capacity) vs `fill_ratio`
(final enrolled / capacity) plays the same "oversubscription pressure ->
enrollment outcome" role using real registrar data instead.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EDA_DIR = DATA_DIR / "eda"
SEMESTER_ORDER = ["Fall 2023", "Spring 2024", "Fall 2024", "Spring 2025", "Fall 2025", "Spring 2026"]

BLUE = "#2a78d6"
GRAY = "#52514e"
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"


def load():
    df = pd.read_csv(DATA_DIR / "enrollment_history.csv")
    df["fill_ratio"] = df["enrolled"] / df["limit"]
    df["reserved_ratio"] = df["reserved"] / df["limit"]
    df["is_waitlisted"] = df["waitlisted"] > 0
    return df


def capacity_utilization(df):
    total_limit = df["limit"].sum()
    total_enrolled = df["enrolled"].sum()
    utilization = total_enrolled / total_limit
    print("=== Capacity utilization (system inefficiency) ===")
    print(f"Total capacity: {total_limit}   Total enrolled: {total_enrolled}")
    print(f"Overall utilization: {utilization:.1%}   Unused capacity: {1 - utilization:.1%}")
    print(f"Sections <50% full: {(df.fill_ratio < 0.5).mean():.1%}   "
          f"<70% full: {(df.fill_ratio < 0.7).mean():.1%}   "
          f">95% full: {(df.fill_ratio > 0.95).mean():.1%}")


def reserved_vs_fill(df):
    r, p = stats.pearsonr(df["reserved_ratio"], df["fill_ratio"])
    slope, intercept, _, _, _ = stats.linregress(df["reserved_ratio"], df["fill_ratio"])
    print()
    print("=== reserved_ratio vs fill_ratio (real-data analog of prior EDA) ===")
    print(f"Pearson r = {r:.3f}   R^2 = {r**2:.3f}   p = {p:.2e}   n = {len(df)}")
    print(f"OLS: fill_ratio = {intercept:.3f} + {slope:.3f} * reserved_ratio")
    return slope, intercept


def waitlist_incidence(df):
    print()
    print("=== Waitlist incidence ===")
    n_wl = int(df["is_waitlisted"].sum())
    print(f"{n_wl}/{len(df)} sections ({n_wl/len(df):.1%}) had any waitlist")
    print(df.groupby("is_waitlisted")[["fill_ratio", "reserved_ratio"]].mean().round(3).to_string())


def semester_trend(df):
    print()
    print("=== Semester trend ===")
    g = df.groupby("semester").agg(
        n_sections=("course_id", "count"),
        total_cap=("limit", "sum"),
        total_enrolled=("enrolled", "sum"),
        mean_fill=("fill_ratio", "mean"),
    ).reindex(SEMESTER_ORDER)
    g["utilization"] = g["total_enrolled"] / g["total_cap"]
    print(g.round(3).to_string())
    return g


def units_effect(df):
    print()
    print("=== Fill ratio by unit count ===")
    print(df.groupby("units")["fill_ratio"].agg(["count", "mean", "std"]).round(3).to_string())


def chronic_under_enrollment(df):
    print()
    print("=== Chronically under-enrolled courses (>=3 offerings, mean fill < 0.6) ===")
    course_num = df["course_id"].str.replace("INDENG ", "", regex=False)
    rep = df.assign(course_num=course_num).groupby("course_num").agg(
        n=("semester", "nunique"), mean_fill=("fill_ratio", "mean"), std_fill=("fill_ratio", "std")
    ).query("n >= 3 and mean_fill < 0.6").sort_values("mean_fill")
    print(rep.round(3).to_string() if len(rep) else "(none)")


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#d8d7d0")
    ax.tick_params(colors=GRAY, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def make_charts(df, slope, intercept, semester_g):
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. reserved_ratio vs fill_ratio scatter + OLS fit line
    fig, ax = plt.subplots(figsize=(6, 4.5), facecolor=SURFACE)
    ax.scatter(df["reserved_ratio"], df["fill_ratio"], s=28, color=BLUE, alpha=0.75,
               edgecolors="white", linewidths=0.5, zorder=3)
    xs = np.linspace(0, df["reserved_ratio"].max(), 50)
    ax.plot(xs, intercept + slope * xs, color=GRAY, linestyle="--", linewidth=2, zorder=2)
    style_axes(ax)
    ax.set_xlabel("Reserved ratio (reserved seats / capacity)")
    ax.set_ylabel("Fill ratio (enrolled / capacity)")
    ax.set_title("Reserved ratio predicts final fill ratio", color=TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "reserved_vs_fill.png", dpi=150)
    plt.close(fig)

    # 2. Semester utilization trend (line, time-ordered)
    fig, ax = plt.subplots(figsize=(6, 4), facecolor=SURFACE)
    x = range(len(semester_g))
    y = semester_g["utilization"].values
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=6, zorder=3)
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.0%}", (xi, yi), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=TEXT)
    style_axes(ax)
    ax.set_xticks(list(x))
    ax.set_xticklabels(semester_g.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Capacity utilization")
    ax.set_ylim(0.6, 1.0)
    ax.set_title("Capacity utilization by semester", color=TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "semester_utilization.png", dpi=150)
    plt.close(fig)

    # 3. Fill ratio distribution
    fig, ax = plt.subplots(figsize=(6, 4), facecolor=SURFACE)
    ax.hist(df["fill_ratio"], bins=16, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    style_axes(ax)
    ax.set_xlabel("Fill ratio (enrolled / capacity)")
    ax.set_ylabel("Number of sections")
    ax.set_title("Distribution of section fill ratios", color=TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "fill_ratio_distribution.png", dpi=150)
    plt.close(fig)

    print()
    print(f"Charts saved to {EDA_DIR}/")


def main():
    df = load()
    capacity_utilization(df)
    slope, intercept = reserved_vs_fill(df)
    waitlist_incidence(df)
    semester_g = semester_trend(df)
    units_effect(df)
    chronic_under_enrollment(df)
    make_charts(df, slope, intercept, semester_g)


if __name__ == "__main__":
    main()
