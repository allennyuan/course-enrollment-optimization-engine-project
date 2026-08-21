"""Preference store for Phase 1 elicitation.

Section VI's concurrency argument depends on the student-facing write being
genuinely trivial: a single INSERT, no solver, no cross-student reads. SQLite in
WAL mode gives us that — concurrent readers never block, and the one writer
holds the lock for microseconds. The expensive MILP runs once, later, from the
admin dashboard, against a closed portal.

`submitted_at` is stored so a resubmission supersedes the earlier ballot without
deleting the audit trail.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .milp_solver import Student

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "preferences.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    sid           TEXT    NOT NULL,
    program       TEXT    NOT NULL,
    is_graduating INTEGER NOT NULL DEFAULT 0,
    completed     TEXT    NOT NULL DEFAULT '[]',
    ranking       TEXT    NOT NULL DEFAULT '[]',
    term_year     INTEGER NOT NULL,
    term_semester TEXT    NOT NULL,
    submitted_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_submissions_lookup
    ON submissions (term_year, term_semester, sid, submitted_at DESC);
"""


@contextmanager
def _connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        yield connection
        connection.commit()
    finally:
        connection.close()


class PreferenceStore:
    """Append-only ballot box. The latest row per student wins."""

    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path)
        with _connect(self.path) as connection:
            connection.executescript(SCHEMA)

    # ---- Phase 1: student writes -----------------------------------------
    def submit(
        self,
        sid: str,
        program: str,
        ranking: list[str],
        completed: list[str] | None = None,
        is_graduating: bool = False,
        term_year: int = 2026,
        term_semester: str = "Spring",
    ) -> int:
        """Record one ballot. Deliberately one INSERT and nothing else."""
        sid = (sid or "").strip()
        if not sid:
            raise ValueError("Student ID is required.")
        if len(set(ranking)) != len(ranking):
            raise ValueError("A course may not be ranked twice.")

        with _connect(self.path) as connection:
            cursor = connection.execute(
                "INSERT INTO submissions (sid, program, is_graduating, completed, ranking,"
                " term_year, term_semester, submitted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid, program, int(is_graduating),
                    json.dumps(sorted(completed or [])), json.dumps(list(ranking)),
                    term_year, term_semester,
                    datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                ),
            )
            return cursor.lastrowid

    # ---- Phase 1 close: admin reads --------------------------------------
    def load_students(self, term_year: int = 2026, term_semester: str = "Spring") -> list[Student]:
        """Latest ballot per student, as solver inputs.

        Supersession keys on `id`, not `submitted_at`: two ballots filed in the
        same second carry identical timestamps, and a MAX(submitted_at) match
        would then return whichever row SQLite happened to visit first. `id` is
        AUTOINCREMENT, so it is a total order on write.
        """
        with _connect(self.path) as connection:
            rows = connection.execute(
                "SELECT sid, program, is_graduating, completed, ranking FROM submissions"
                " WHERE id IN ("
                "   SELECT MAX(id) FROM submissions"
                "    WHERE term_year = ? AND term_semester = ?"
                "    GROUP BY sid"
                " ) ORDER BY sid",
                (term_year, term_semester),
            ).fetchall()

        return [
            Student(
                sid=row["sid"],
                program=row["program"],
                is_graduating=bool(row["is_graduating"]),
                completed=frozenset(json.loads(row["completed"])),
                ranking=tuple(json.loads(row["ranking"])),
            )
            for row in rows
        ]

    def count(self, term_year: int = 2026, term_semester: str = "Spring") -> int:
        with _connect(self.path) as connection:
            row = connection.execute(
                "SELECT COUNT(DISTINCT sid) AS n FROM submissions"
                " WHERE term_year = ? AND term_semester = ?",
                (term_year, term_semester),
            ).fetchone()
        return row["n"]

    def seed(self, students: list[Student], term_year: int = 2026,
             term_semester: str = "Spring") -> int:
        """Bulk-load a cohort (demo/load-test only)."""
        for student in students:
            self.submit(
                sid=student.sid, program=student.program, ranking=list(student.ranking),
                completed=sorted(student.completed), is_graduating=student.is_graduating,
                term_year=term_year, term_semester=term_semester,
            )
        return len(students)

    def clear(self, term_year: int | None = None, term_semester: str = "Spring") -> None:
        with _connect(self.path) as connection:
            if term_year is None:
                connection.execute("DELETE FROM submissions")
            else:
                connection.execute(
                    "DELETE FROM submissions WHERE term_year = ? AND term_semester = ?",
                    (term_year, term_semester),
                )
