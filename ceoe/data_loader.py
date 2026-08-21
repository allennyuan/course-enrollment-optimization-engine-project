"""Section IX ingestion adapter: catalog spreadsheet -> Section IV MILP parameters.

One row of `Enrollment Data.xlsx` is one (year, semester, course) offering. This
module turns a single term's rows into the sets and parameters the Section V
solver consumes: U_c (capacity), u_c (units), q_c (reserved seats), C (conflict
pairs), and the prerequisite map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .schedule import MeetingPattern, derive_conflicts, parse_meeting_pattern

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "enrollment_data.xlsx"

REQUIRED_COLUMNS = (
    "Year", "Semester", "Course_Code", "Unit", "Is_Elective", "Prerequisite",
    "Instructor", "Time_Slot", "Capacity", "Reserved_MAnalytics",
    "Peak_Enrolled", "Final_Enrolled", "Drop_Rate",
)


def _clean_text(value) -> str | None:
    """Normalise a cell to a trimmed string, or None when it is blank/NaN.

    Course codes in the source file use non-breaking spaces ("INDENG\xa0290\xa0#01"),
    which silently break dict lookups against anything typed by hand.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).replace("\xa0", " ").strip()
    text = " ".join(text.split())
    return text or None


def _clean_number(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


@dataclass(frozen=True)
class Course:
    """A single course offering in one term."""

    code: str
    units: int
    is_elective: bool
    prereqs: tuple[str, ...]
    instructor: str | None
    pattern: MeetingPattern | None
    raw_time_slot: str | None
    capacity: int | None
    reserved_manalytics: int
    peak_enrolled: int | None
    final_enrolled: int | None
    drop_rate: float | None

    @property
    def is_offered(self) -> bool:
        """A course is biddable only if it has both a room and a meeting time.

        Rows with a blank Time_Slot are placeholder catalog entries for terms the
        section was not actually taught (e.g. INDENG 290 #05 in 2023); admitting
        them would let the solver assign students to a class that does not exist.
        """
        return self.pattern is not None and (self.capacity is None or self.capacity > 0)


@dataclass
class Catalog:
    """The offered courses for one term, plus the derived MILP parameters."""

    year: int
    semester: str
    courses: dict[str, Course] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    # ---- Section IV sets -------------------------------------------------
    # Every set below filters on `is_offered`. `load_catalog` already drops
    # unoffered rows, but enforcing it here too means a Catalog assembled by
    # hand (tests, what-if scenarios, a future API feed) cannot smuggle a
    # cancelled section into the model.
    @property
    def electives(self) -> list[str]:
        """Set J: the biddable elective courses the MILP assigns."""
        return sorted(
            c.code for c in self.courses.values() if c.is_elective and c.is_offered
        )

    @property
    def core(self) -> list[str]:
        """Mandatory (non-elective) courses. Not assigned, but they consume
        units and block time slots for every student in the cohort."""
        return sorted(
            c.code for c in self.courses.values() if not c.is_elective and c.is_offered
        )

    # ---- Section IV parameters ------------------------------------------
    @property
    def capacities(self) -> dict[str, int]:
        """U_c. `None` marks an uncapped section (no seat limit published)."""
        return {code: self.courses[code].capacity for code in self.electives}

    @property
    def units(self) -> dict[str, int]:
        return {code: course.units for code, course in self.courses.items()}

    @property
    def quotas(self) -> dict[str, int]:
        """q_c. Only courses with a non-zero reservation constrain the model."""
        return {
            code: self.courses[code].reserved_manalytics
            for code in self.electives
            if self.courses[code].reserved_manalytics > 0
        }

    @property
    def patterns(self) -> dict[str, MeetingPattern | None]:
        return {
            code: self.courses[code].pattern for code in (*self.electives, *self.core)
        }

    @property
    def conflicts(self) -> list[tuple[str, str]]:
        """Set C, derived from meeting patterns rather than hand-maintained."""
        return derive_conflicts(self.patterns)

    @property
    def prereqs(self) -> dict[str, tuple[str, ...]]:
        """Course -> courses that must ALL appear on the transcript first.

        The catalog lists them comma-separated ("INDENG 240, INDENG 241"), which
        the registrar reads as a conjunction.
        """
        return {code: course.prereqs for code, course in self.courses.items() if course.prereqs}

    def eligible_courses(self, completed: set[str]) -> set[str]:
        """Electives whose prerequisites are satisfied by `completed`."""
        return {
            code for code in self.electives
            if set(self.courses[code].prereqs) <= completed
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"<Catalog {self.semester} {self.year}: {len(self.electives)} electives, "
                f"{len(self.core)} core, {len(self.conflicts)} conflict pairs>")


def load_frame(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """Read the workbook and normalise it. Raises if the schema drifted."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Enrollment workbook not found: {path}")

    frame = pd.read_excel(path)
    frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="all")

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected column(s): {', '.join(missing)}")

    frame["Course_Code"] = frame["Course_Code"].map(_clean_text)
    frame["Semester"] = frame["Semester"].map(_clean_text)
    frame["Instructor"] = frame["Instructor"].map(_clean_text)
    frame["Time_Slot"] = frame["Time_Slot"].map(_clean_text)
    frame["Prerequisite"] = frame["Prerequisite"].map(_clean_text)
    frame["Year"] = frame["Year"].map(_clean_number)
    return frame[frame["Course_Code"].notna() & frame["Year"].notna()].copy()


def _row_to_course(row) -> Course:
    prereq_text = _clean_text(row["Prerequisite"])
    prereqs = tuple(p.strip() for p in prereq_text.split(",") if p.strip()) if prereq_text else ()

    capacity = _clean_number(row["Capacity"])
    reserved = _clean_number(row["Reserved_MAnalytics"]) or 0.0
    time_slot = _clean_text(row["Time_Slot"])

    return Course(
        code=_clean_text(row["Course_Code"]),
        units=int(_clean_number(row["Unit"]) or 0),
        is_elective=bool(row["Is_Elective"]),
        prereqs=prereqs,
        instructor=_clean_text(row["Instructor"]),
        pattern=parse_meeting_pattern(time_slot),
        raw_time_slot=time_slot,
        capacity=int(capacity) if capacity is not None else None,
        reserved_manalytics=int(reserved),
        peak_enrolled=int(_clean_number(row["Peak_Enrolled"]))
        if _clean_number(row["Peak_Enrolled"]) is not None else None,
        final_enrolled=int(_clean_number(row["Final_Enrolled"]))
        if _clean_number(row["Final_Enrolled"]) is not None else None,
        drop_rate=_clean_number(row["Drop_Rate"]),
    )


def load_catalog(
    year: int | None = None,
    semester: str = "Spring",
    path: str | Path = DEFAULT_DATA,
) -> Catalog:
    """Build the Catalog for one term. `year=None` selects the most recent term."""
    frame = load_frame(path)
    term = frame[frame["Semester"].str.casefold() == semester.casefold()]
    if term.empty:
        available = sorted(frame["Semester"].dropna().unique())
        raise ValueError(f"No rows for semester {semester!r}. Available: {available}")

    if year is None:
        year = int(term["Year"].max())
    term = term[term["Year"] == year]
    if term.empty:
        available = sorted(int(y) for y in frame["Year"].dropna().unique())
        raise ValueError(f"No {semester} rows for {year}. Available years: {available}")

    catalog = Catalog(year=year, semester=semester)
    for _, row in term.iterrows():
        course = _row_to_course(row)
        if course.is_offered:
            catalog.courses[course.code] = course
        elif course.pattern is None:
            catalog.skipped[course.code] = "not scheduled this term (blank Time_Slot)"
        else:
            catalog.skipped[course.code] = "no seats (Capacity <= 0)"
    return catalog


def historical_frame(
    semester: str = "Spring",
    path: str | Path = DEFAULT_DATA,
) -> pd.DataFrame:
    """Per-offering history used by the admin dashboard's trend panel.

    Section VIII trains on these columns; here they only power the capacity and
    drop-rate context an administrator wants next to a proposed assignment.
    """
    frame = load_frame(path)
    frame = frame[frame["Semester"].str.casefold() == semester.casefold()].copy()
    frame["Year"] = frame["Year"].astype(int)
    frame["Fill_Rate"] = frame["Final_Enrolled"] / frame["Capacity"]
    return frame.sort_values(["Course_Code", "Year"]).reset_index(drop=True)
