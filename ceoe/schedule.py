"""Meeting-pattern parsing and time-conflict detection.

The catalog stores meeting patterns as free text ("Mo, We 05:00 pm - 06:29 pm").
Section IV's conflict set C is defined over course *pairs*, so we parse those
strings into comparable intervals and derive C automatically instead of
hand-maintaining a conflict list that goes stale every semester.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

DAY_TOKENS = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")

_PATTERN = re.compile(
    r"^(?P<days>(?:%s)(?:\s*,\s*(?:%s))*)\s+"
    r"(?P<start>\d{1,2}:\d{2}\s*[apAP]\.?[mM]\.?)\s*-\s*"
    r"(?P<end>\d{1,2}:\d{2}\s*[apAP]\.?[mM]\.?)\s*$" % ("|".join(DAY_TOKENS), "|".join(DAY_TOKENS))
)


def _to_minutes(clock: str) -> int:
    """'05:00 pm' -> 1020 (minutes since midnight)."""
    clock = clock.replace(".", "").strip().lower()
    hhmm, meridiem = clock[:-2].strip(), clock[-2:]
    hours, minutes = (int(part) for part in hhmm.split(":"))
    if meridiem == "pm" and hours != 12:
        hours += 12
    elif meridiem == "am" and hours == 12:
        hours = 0
    return hours * 60 + minutes


@dataclass(frozen=True)
class MeetingPattern:
    days: frozenset[str]
    start: int  # minutes since midnight
    end: int

    def overlaps(self, other: "MeetingPattern") -> bool:
        """True when the two patterns share a weekday and their clock ranges intersect.

        Half-open comparison, so a class ending at 10:59 and one starting at
        11:00 do not conflict.
        """
        if not self.days & other.days:
            return False
        return self.start < other.end and other.start < self.end

    def __str__(self) -> str:
        ordered = [d for d in DAY_TOKENS if d in self.days]
        return f"{','.join(ordered)} {self.start // 60:02d}:{self.start % 60:02d}" \
               f"-{self.end // 60:02d}:{self.end % 60:02d}"


def parse_meeting_pattern(raw: str | None) -> MeetingPattern | None:
    """Parse a catalog meeting string. Returns None for blank/unparseable input.

    An unscheduled course cannot conflict with anything, so returning None (and
    letting the caller skip it) is the correct degenerate behaviour: we would
    rather under-constrain than invent a conflict.
    """
    if raw is None:
        return None
    text = str(raw).replace("\xa0", " ").strip()
    if not text or text.lower() in {"nan", "none", "tba", "tbd"}:
        return None
    match = _PATTERN.match(re.sub(r"\s+", " ", text))
    if match is None:
        return None
    days = frozenset(d.strip() for d in match.group("days").split(","))
    start, end = _to_minutes(match.group("start")), _to_minutes(match.group("end"))
    if end <= start:
        return None
    return MeetingPattern(days=days, start=start, end=end)


def derive_conflicts(patterns: dict[str, MeetingPattern | None]) -> list[tuple[str, str]]:
    """Build the conflict set C from a {course: pattern} map.

    Returns sorted, de-duplicated (c1, c2) pairs with c1 < c2 so the solver
    generates one constraint per unordered pair.
    """
    scheduled = {c: p for c, p in patterns.items() if p is not None}
    return sorted(
        (c1, c2)
        for c1, c2 in combinations(sorted(scheduled), 2)
        if scheduled[c1].overlaps(scheduled[c2])
    )
