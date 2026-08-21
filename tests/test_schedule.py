"""Meeting-pattern parsing and conflict derivation."""

import pytest

from ceoe.schedule import derive_conflicts, parse_meeting_pattern


def test_parses_multi_day_pattern():
    pattern = parse_meeting_pattern("Mo, We 05:00 pm - 06:29 pm")
    assert pattern.days == {"Mo", "We"}
    assert pattern.start == 17 * 60
    assert pattern.end == 18 * 60 + 29


def test_parses_single_day_and_noon_boundary():
    assert parse_meeting_pattern("Tu 12:30 pm - 03:29 pm").start == 12 * 60 + 30
    assert parse_meeting_pattern("Mo 12:00 am - 01:00 am").start == 0


@pytest.mark.parametrize("raw", [None, "", "   ", "TBA", "nan", "Mo 5pm-6pm", "Xx 01:00 pm - 02:00 pm"])
def test_unparseable_patterns_return_none(raw):
    assert parse_meeting_pattern(raw) is None


def test_nonbreaking_space_is_tolerated():
    assert parse_meeting_pattern("Mo,\xa0We\xa009:00 am - 09:59 am") is not None


def test_overlap_requires_a_shared_day():
    monday = parse_meeting_pattern("Mo 01:00 pm - 02:00 pm")
    tuesday = parse_meeting_pattern("Tu 01:00 pm - 02:00 pm")
    assert not monday.overlaps(tuesday)


def test_back_to_back_classes_do_not_conflict():
    """The catalog's :59 end times exist precisely so these chain."""
    earlier = parse_meeting_pattern("Mo, We 10:00 am - 10:59 am")
    later = parse_meeting_pattern("Mo, We 11:00 am - 11:59 am")
    assert not earlier.overlaps(later)
    assert not later.overlaps(earlier)


def test_partial_overlap_conflicts():
    first = parse_meeting_pattern("Mo, We 10:00 am - 11:29 am")
    second = parse_meeting_pattern("Mo, We, Fr 11:00 am - 11:59 am")
    assert first.overlaps(second)


def test_derive_conflicts_is_sorted_and_deduplicated():
    patterns = {
        "B": parse_meeting_pattern("Mo 01:00 pm - 02:00 pm"),
        "A": parse_meeting_pattern("Mo 01:30 pm - 02:30 pm"),
        "C": parse_meeting_pattern("Fr 09:00 am - 10:00 am"),
        "D": None,
    }
    assert derive_conflicts(patterns) == [("A", "B")]


def test_unscheduled_courses_never_conflict():
    patterns = {"A": None, "B": None}
    assert derive_conflicts(patterns) == []
