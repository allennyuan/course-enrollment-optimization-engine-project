"""Synthetic cohort generation for load-testing and dashboard demos.

Phase 1 preferences do not exist until the student portal closes, so the solver
has to be validated against a stand-in cohort. Rather than sampling rankings
uniformly (which makes every capacity constraint slack and the model trivially
easy), we sample them proportional to each course's historical `Final_Enrolled`.
That reproduces the real difficulty of the problem: a handful of courses absorb
most of the demand and the capacity constraints actually bind.

Cohort composition follows Section IX: 86 MAnalytics, ~109 MEng IEOR, and the
balance MS/PhD, for roughly 250 graduate students competing for these electives.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .data_loader import Catalog, historical_frame
from .milp_solver import MANALYTICS, Student

# Prerequisite courses taught in prior terms. They never appear in the Spring
# elective catalog, so transcripts have to supply them.
FOUNDATION_COURSES = (
    "INDENG 221", "INDENG 222", "INDENG 240", "INDENG 241", "INDENG 242", "INDENG 242A",
)


@dataclass(frozen=True)
class CohortSpec:
    """Section IX cohort composition."""

    n_manalytics: int = 86
    n_meng: int = 109
    n_phd: int = 55
    graduating_share: float = 0.45          # sigma_i = 1.5 applies to these
    min_ranked: int = 3
    max_ranked: int = 5
    # Probability a student has completed a given foundation course, by program.
    # MAnalytics is a lockstep 11-month program, so its transcripts are uniform;
    # MEng and PhD students arrive with scattered backgrounds.
    prereq_probability: dict[str, float] = None

    @property
    def size(self) -> int:
        return self.n_manalytics + self.n_meng + self.n_phd


DEFAULT_PREREQ_PROBABILITY = {MANALYTICS: 0.92, "MEng": 0.70, "MS/PhD": 0.55}


def course_popularity(catalog: Catalog, semester: str = "Spring") -> dict[str, float]:
    """Sampling weights from historical enrollment.

    Falls back to capacity (then to a flat weight) for sections with no history,
    e.g. a INDENG 290 topic offered for the first time.
    """
    history = historical_frame(semester=semester)
    history["Course_Code"] = history["Course_Code"].str.replace("\xa0", " ", regex=False)
    means = (
        history.groupby("Course_Code")["Final_Enrolled"]
        .mean()
        .dropna()
        .to_dict()
    )
    weights: dict[str, float] = {}
    for code in catalog.electives:
        historical = means.get(code)
        if historical and historical > 0:
            weights[code] = float(historical)
        else:
            weights[code] = float(catalog.capacities.get(code) or 30) * 0.6
    return weights


def _weighted_sample_without_replacement(
    population: list[str], weights: list[float], k: int, rng: random.Random
) -> list[str]:
    """Draw k distinct items with probability proportional to weight.

    Implemented by repeated normalised draws; k is at most 5 here, so the
    quadratic cost is irrelevant and the semantics stay obvious.
    """
    pool = list(population)
    pool_weights = list(weights)
    chosen: list[str] = []
    for _ in range(min(k, len(pool))):
        total = sum(pool_weights)
        if total <= 0:
            pick = rng.randrange(len(pool))
        else:
            target, cumulative, pick = rng.random() * total, 0.0, len(pool) - 1
            for index, weight in enumerate(pool_weights):
                cumulative += weight
                if cumulative >= target:
                    pick = index
                    break
        chosen.append(pool.pop(pick))
        pool_weights.pop(pick)
    return chosen


def generate_cohort(
    catalog: Catalog,
    spec: CohortSpec | None = None,
    seed: int = 2026,
) -> list[Student]:
    """Build a reproducible synthetic cohort for `catalog`."""
    spec = spec or CohortSpec()
    rng = random.Random(seed)
    probabilities = spec.prereq_probability or DEFAULT_PREREQ_PROBABILITY

    popularity = course_popularity(catalog)
    courses = catalog.electives
    weights = [popularity[code] for code in courses]

    students: list[Student] = []
    programs = (
        [(MANALYTICS, spec.n_manalytics), ("MEng", spec.n_meng), ("MS/PhD", spec.n_phd)]
    )

    for program, count in programs:
        probability = probabilities.get(program, 0.7)
        for index in range(count):
            sid = f"{program.replace('/', '')[:4].upper()}{index + 1:03d}"
            completed = {
                course for course in FOUNDATION_COURSES if rng.random() < probability
            }
            # A student who took the Spring version of a foundation course last
            # year should not re-rank it; keep transcripts and rankings disjoint.
            eligible = sorted(catalog.eligible_courses(completed) - completed)
            if not eligible:
                students.append(Student(sid=sid, program=program, completed=frozenset(completed)))
                continue

            eligible_weights = [popularity.get(code, 1.0) for code in eligible]
            k = rng.randint(spec.min_ranked, spec.max_ranked)
            ranking = _weighted_sample_without_replacement(eligible, eligible_weights, k, rng)

            students.append(
                Student(
                    sid=sid,
                    program=program,
                    is_graduating=rng.random() < spec.graduating_share,
                    completed=frozenset(completed),
                    ranking=tuple(ranking),
                )
            )
    return students
