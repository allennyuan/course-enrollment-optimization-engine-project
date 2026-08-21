"""Build data/enrollment_history.csv with real UC Berkeley IEOR section
enrollment data for six semesters (Fall 2023 - Spring 2026).

Background: classes.berkeley.edu's search/listing pages
(/search/class?f[0]=subject_area:5426&f[1]=term:<id>) are the only way to
enumerate a semester's section URLs, but robots.txt disallows /search/ for
automated crawlers. Individual section detail pages (/content/...) are not
disallowed and contain real enrollment numbers (enrolledCount/waitlistedCount/
maxEnroll) in an embedded JSON blob, plus course/units/instructor/meeting
info in the rendered HTML - but there's no robots-compliant way to discover
which /content/ URLs exist for a given semester without crawling /search/.

So URL discovery is manual: a human browses the (correctly faceted, subject
area 5426 = "Industrial Engineering and Operations Research") listing pages
for each semester and collects the section links, saved one-per-line under
data/section_urls/<semester_slug>.txt. This script then fetches and parses
only those already-known, robots-permitted /content/ URLs.

If a semester has no URL list yet (or none of its pages parse), that
semester falls back to synthetic data using the EDA-derived relationship
between a section's reserved ratio (fraction of capacity pre-reserved ahead
of general registration, in [0, 1]) and its drop rate:
    drop_rate = 0.12 + 0.68 * reserved_ratio   (r = 0.78, R^2 = 0.61)

Output: data/enrollment_history.csv with columns
    course_id, semester, enrolled, waitlisted, limit, units, time_slot,
    instructor, source
Raw fetched HTML is saved under data/raw/<semester_slug>/.
"""

import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
SECTION_URLS_DIR = REPO_ROOT / "data" / "section_urls"
OUTPUT_CSV = REPO_ROOT / "data" / "enrollment_history.csv"

# Drupal's internal term node IDs (not SIS term codes) - discovered from the
# term facet on the (robots-disallowed, manually-browsed) listing page.
TERM_IDS = {
    "Fall 2023": "7697",
    "Spring 2024": "7698",
    "Fall 2024": "7699",
    "Spring 2025": "8558",
    "Fall 2025": "8573",
    "Spring 2026": "8576",
}

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ieor-enrollment-ml/1.0; research script)"
}
REQUEST_DELAY_SECONDS = 0.4

SECTION_COLUMNS = [
    "course_id", "semester", "enrolled", "waitlisted", "limit", "reserved",
    "manalytics_reserved", "units", "time_slot", "instructor", "source",
]

IEOR_COURSES = [
    ("IEOR 130", 4), ("IEOR 135", 3), ("IEOR 142", 3), ("IEOR 151", 3),
    ("IEOR 160", 4), ("IEOR 165", 3), ("IEOR 166", 3), ("IEOR 172", 3),
    ("IEOR 174", 3), ("IEOR 185", 3), ("IEOR 188", 3), ("IEOR 190", 2),
    ("IEOR 222", 3), ("IEOR 240", 3), ("IEOR 253", 3), ("IEOR 256", 3),
    ("IEOR 260", 3), ("IEOR 264", 3), ("IEOR 266A", 3), ("IEOR 290", 3),
]

TIME_SLOTS = [
    "MWF 9:00-10:00AM", "MWF 10:00-11:00AM", "TuTh 9:30-11:00AM",
    "TuTh 11:00-12:30PM", "TuTh 12:30-2:00PM", "MW 2:00-3:30PM",
    "MWF 1:00-2:00PM", "TuTh 2:00-3:30PM", "MW 3:30-5:00PM",
]

JSON_BLOB_RE = re.compile(
    r'data-drupal-selector="drupal-settings-json">(\{.*?\})</script>', re.DOTALL
)
COURSE_NAME_RE = re.compile(r'class="sf--title--name">([^<]+)</span>')
UNITS_RE = re.compile(r"Units:</span>\s*([\d.]+)")
INSTRUCTOR_RE = re.compile(
    r'class="sf--instructors">\s*<p>\s*(?:<span[^>]*></span>\s*)?([^<]+?)\s*</p>', re.DOTALL
)
MEETING_DAYS_RE = re.compile(r'class="sf--meeting-days">.*?<span>([^<]+)</span>', re.DOTALL)
MEETING_TIME_RE = re.compile(r'class="sf--meeting-time">.*?<span>([^<]+)</span>', re.DOTALL)


def semester_slug(semester: str) -> str:
    return semester.lower().replace(" ", "_")


def load_section_urls(semester: str):
    path = SECTION_URLS_DIR / f"{semester_slug(semester)}.txt"
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def fetch_detail_page(url: str, semester: str):
    """Fetch one section detail page (robots.txt-permitted) and save the raw
    HTML for provenance. Returns the HTML text, or None on failure."""
    try:
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=20)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"[warn] request failed for {url}: {exc}")
        return None

    raw_dir = RAW_DIR / semester_slug(semester)
    raw_dir.mkdir(parents=True, exist_ok=True)
    slug = url.rstrip("/").rsplit("/", 1)[-1]
    (raw_dir / f"{slug}.html").write_text(resp.text)
    return resp.text


def parse_detail_page(html: str, semester: str):
    """Extract real enrollment fields from a section detail page. The
    numeric enrolled/waitlisted/capacity counts come from a JSON blob Drupal
    embeds for the page's enrollment-status widget; course/units/instructor/
    meeting time come from the rendered HTML. Returns None if the page
    doesn't contain the expected structure.

    The JSON has an `available` block (always present) and a `history`
    block (only present for the ~3 most recent semesters). Where both
    exist, `available.waitlistedCount` is sometimes stale/zeroed while
    `history` holds the real count - so waitlisted takes the max of the two.
    enrolled/limit have always matched between the two where both exist."""
    json_match = JSON_BLOB_RE.search(html)
    if not json_match:
        return None
    try:
        data = json.loads(json_match.group(1))
        enrollment = data["ucb"]["enrollment"]
        avail = enrollment["available"]["enrollmentStatus"]
        enrolled = avail["enrolledCount"]
        waitlisted = avail["waitlistedCount"]
        limit = avail["maxEnroll"]
        reserved = avail["reservedCount"]
        hist = (enrollment.get("history") or {}).get("enrollmentStatus")
        if hist is not None:
            waitlisted = max(waitlisted, hist["waitlistedCount"])

        # `reserved` above is ALL reservation groups combined (majors,
        # class-standing, etc.) - seatReservations breaks it down by group,
        # so we can pull out real Master-of-Analytics-specific seats rather
        # than treating the aggregate as a MAnalytics stand-in.
        manalytics_reserved = sum(
            r.get("maxEnroll", 0) for r in avail.get("seatReservations", [])
            if "Master of Analytics" in r.get("requirementGroup", {}).get("description", "")
        )
    except (KeyError, TypeError, ValueError):
        return None

    course_m = COURSE_NAME_RE.search(html)
    units_m = UNITS_RE.search(html)
    if not course_m or not units_m:
        return None

    instructor_m = INSTRUCTOR_RE.search(html)
    days_m = MEETING_DAYS_RE.search(html)
    time_m = MEETING_TIME_RE.search(html)
    time_slot = " ".join(m.group(1).strip() for m in (days_m, time_m) if m)

    return {
        "course_id": course_m.group(1).strip(),
        "semester": semester,
        "enrolled": enrolled,
        "waitlisted": waitlisted,
        "limit": limit,
        "reserved": reserved,
        "manalytics_reserved": manalytics_reserved,
        "units": float(units_m.group(1)),
        "time_slot": time_slot,
        "instructor": instructor_m.group(1).strip() if instructor_m else "Staff",
        "source": "scraped",
    }


def scrape_semester_from_urls(semester: str, urls: list):
    rows = []
    for i, url in enumerate(urls):
        html = fetch_detail_page(url, semester)
        if html is not None:
            row = parse_detail_page(html, semester)
            if row is not None:
                rows.append(row)
            else:
                print(f"[warn] Could not parse enrollment data from {url}")
        if i < len(urls) - 1:
            time.sleep(REQUEST_DELAY_SECONDS)
    return rows


def generate_synthetic_semester(semester: str, rng: random.Random):
    """Synthesize section-level rows for one semester.

    `reserved_ratio` (fraction of a section's capacity pre-reserved ahead of
    general registration, in [0, 1]) drives `drop_rate` per the EDA fit.
    Raw oversubscription (which drives the waitlist) is modeled separately
    via `demand_ratio` since the EDA only specifies the reserved/drop
    relationship, not overall demand. `enrolled` reflects the drop already
    having happened - matching what a live scrape would show post add/drop.
    """
    rows = []
    n_courses = rng.randint(14, len(IEOR_COURSES))
    for course_id, units in rng.sample(IEOR_COURSES, k=n_courses):
        limit = rng.randint(20, 90)
        demand_ratio = rng.uniform(0.5, 1.3)
        reserved_ratio = rng.uniform(0.0, 1.0)
        noise = rng.gauss(0, 0.16)
        drop_rate = min(max(0.12 + 0.68 * reserved_ratio + noise, 0.03), 0.85)

        demand = round(limit * demand_ratio)
        waitlisted = max(0, demand - limit)
        pre_drop_enrolled = min(demand, limit)
        enrolled = max(0, round(pre_drop_enrolled * (1 - drop_rate)))

        rows.append({
            "course_id": course_id,
            "semester": semester,
            "enrolled": enrolled,
            "waitlisted": waitlisted,
            "limit": limit,
            "reserved": round(limit * reserved_ratio),
            "manalytics_reserved": round(limit * reserved_ratio * rng.uniform(0.3, 0.7)),
            "units": units,
            "time_slot": rng.choice(TIME_SLOTS),
            "instructor": "Staff",
            "source": "synthetic",
        })
    return rows


def main():
    rng = random.Random(42)
    all_rows = []

    for semester in TERM_IDS:
        urls = load_section_urls(semester)
        rows = []
        if urls:
            print(f"[info] Fetching {len(urls)} section pages for {semester}...")
            rows = scrape_semester_from_urls(semester, urls)
            if not rows:
                print(f"[warn] None of {semester}'s section pages parsed; "
                      "falling back to synthetic data.")
        else:
            print(f"[warn] No section URL list at "
                  f"data/section_urls/{semester_slug(semester)}.txt for {semester}; "
                  "falling back to synthetic data.")
        if not rows:
            rows = generate_synthetic_semester(semester, rng)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows, columns=SECTION_COLUMNS)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    n_scraped = int((df["source"] == "scraped").sum())
    n_synthetic = int((df["source"] == "synthetic").sum())
    print(f"Wrote {len(df)} rows to {OUTPUT_CSV} ({n_scraped} scraped, "
          f"{n_synthetic} synthetic).")


if __name__ == "__main__":
    main()
