"""Section VI — Phase 1 static elicitation: the Plotly Dash UI.

The dual-entry asynchronous design from the log, built for real:

  Student Terminal  — open for 7 days. Every interaction is a dropdown change or
                      a single-row INSERT. No solver is imported into this path,
                      so a thousand simultaneous submissions cost a thousand
                      microsecond writes rather than a thousand MILP solves.

  Admin Dashboard   — used once, after the portal closes. One click builds and
                      solves the whole cohort's assignment and renders the
                      outcome. This is the only place `solve_enrollment` is called.

The elicitation UI does more than collect ordinals: it filters each rank
dropdown to the courses the student is actually eligible for, and previews the
unit and conflict consequences live. Catching an illegal bid at elicitation time
is strictly better than discovering at solve time that the student's ballot was
half unusable.

Run with:  python -m ceoe.app
"""

from __future__ import annotations

import io

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, no_update

from .cohort import FOUNDATION_COURSES, generate_cohort
from .data_loader import load_catalog, load_frame
from .milp_solver import MANALYTICS, SolverConfig, solve_enrollment
from .store import PreferenceStore

N_RANKS = 5
PROGRAMS = [MANALYTICS, "MEng", "MS/PhD"]
SEMESTER = "Spring"

PALETTE = {
    "primary": "#0b6bcb", "accent": "#8a4fbd", "good": "#1f9d55",
    "warn": "#c77700", "bad": "#c0392b", "muted": "#6b7280",
}

store = PreferenceStore()
_available_years = sorted(int(y) for y in load_frame()["Year"].dropna().unique())
DEFAULT_YEAR = max(_available_years)

# The single active enrollment term. Students always submit here; the admin's
# Term dropdown may point at other years to re-run historical catalogs or seeded
# what-ifs, but real ballots only ever exist for the active term. Making this an
# explicit constant (rather than an implicit reuse of DEFAULT_YEAR) is what lets
# the UI say plainly which term a submission or a solve is actually operating on.
ACTIVE_TERM = DEFAULT_YEAR

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="CEOE — Course Enrollment Optimization Engine",
    suppress_callback_exceptions=True,
)
server = app.server  # WSGI entry point for deployment


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
def kpi_card(label: str, value, hint: str = "", colour: str = PALETTE["primary"]):
    return dbc.Card(
        dbc.CardBody([
            html.Div(label, className="text-uppercase small text-muted fw-bold"),
            html.Div(value, className="fs-3 fw-bold", style={"color": colour}),
            html.Div(hint, className="small text-muted"),
        ]),
        className="h-100 shadow-sm",
    )


def section_title(text: str, subtitle: str = ""):
    return html.Div([
        html.H4(text, className="mb-0"),
        html.Div(subtitle, className="text-muted small mb-3"),
    ])


def student_terminal():
    return dbc.Card(dbc.CardBody([
        section_title(
            "Phase 1 · Student Terminal",
            "Rank up to five electives. Submitting writes one row to the local "
            "database — no optimisation runs while the portal is open.",
        ),
        dbc.Alert(f"Enrolling for {SEMESTER} {ACTIVE_TERM} (active term).",
                  color="light", className="border py-2 small mb-3"),
        dbc.Row([
            dbc.Col([
                dbc.Label("Student ID", html_for="sid-input"),
                dbc.Input(id="sid-input", placeholder="e.g. MANA042", type="text", debounce=True),
            ], md=4),
            dbc.Col([
                dbc.Label("Program", html_for="program-input"),
                dcc.Dropdown(id="program-input", options=PROGRAMS, value=MANALYTICS, clearable=False),
            ], md=4),
            dbc.Col([
                dbc.Label("Standing"),
                dbc.Switch(id="graduating-input", label="Graduating this term (priority weight ×1.5)",
                           value=False, className="mt-2"),
            ], md=4),
        ], className="mb-3"),

        dbc.Row([dbc.Col([
            dbc.Label("Completed prerequisite coursework", html_for="transcript-input"),
            dcc.Dropdown(id="transcript-input", options=list(FOUNDATION_COURSES),
                         multi=True, placeholder="Select every course already on your transcript"),
            dbc.FormText("Rank options are filtered to the courses you are eligible for."),
        ])], className="mb-3"),

        html.Hr(),
        dbc.Label("Ordinal preferences", className="fw-bold"),
        html.Div(id="rank-rows"),
        html.Div(id="live-feedback", className="mt-3"),

        dbc.Button("Submit Preferences", id="submit-btn", color="primary",
                   className="mt-3", n_clicks=0),
        html.Div(id="student-msg", className="mt-3"),
    ]), className="shadow-sm")


def rank_rows():
    """Five rank selectors. Rank 1 is worth 100 points, rank 5 is worth 20."""
    points = SolverConfig().rank_points
    return [
        dbc.Row([
            dbc.Col(dbc.Badge(f"Rank {i + 1}", color="primary" if i == 0 else "secondary",
                              className="mt-2"), width="auto"),
            dbc.Col(dcc.Dropdown(id=f"rank-{i + 1}", placeholder=f"Select rank {i + 1} course")),
            dbc.Col(html.Span(f"{points[i]} pts", className="text-muted small mt-2 d-inline-block"),
                    width="auto"),
        ], className="mb-2 align-items-center")
        for i in range(N_RANKS)
    ]


def admin_dashboard():
    return dbc.Card(dbc.CardBody([
        section_title(
            "Phase 1 · Admin Dashboard",
            "Run once the portal has closed. One MILP solve assigns the entire cohort.",
        ),
        dbc.Row([
            dbc.Col([
                dbc.Label("Term"),
                dcc.Dropdown(id="term-year", options=_available_years,
                             value=DEFAULT_YEAR, clearable=False),
            ], md=2),
            dbc.Col([
                dbc.Label("Max units (Phase 1 cap)"),
                dcc.Slider(id="max-units", min=6, max=18, step=1, value=12,
                           marks={u: str(u) for u in range(6, 19, 3)}),
            ], md=3),
            dbc.Col([
                dbc.Label("Minimum course load"),
                dcc.Slider(id="min-courses", min=0, max=5, step=1, value=3,
                           marks={c: str(c) for c in range(6)}),
            ], md=3),
            dbc.Col([
                dbc.Label("Seniority multiplier"),
                dcc.Slider(id="senior-mult", min=1.0, max=2.0, step=0.1, value=1.5,
                           marks={1.0: "1.0", 1.5: "1.5", 2.0: "2.0"}),
            ], md=2),
            dbc.Col([
                dbc.Label("MAnalytics quota"),
                dbc.RadioItems(
                    id="quota-mode",
                    options=[
                        {"label": "Reserved seats", "value": "reserved"},
                        {"label": "Hard minimum", "value": "hard_min"},
                        {"label": "Off", "value": "off"},
                    ],
                    value="reserved",
                ),
            ], md=2),
        ], className="mb-3"),

        dbc.Row([dbc.Col(dbc.Checklist(
            id="constraint-toggles",
            options=[
                {"label": "Capacity (Eq 2)", "value": "capacity"},
                {"label": "Unit cap (Eq 3)", "value": "units"},
                {"label": "Time conflicts (Eq 4)", "value": "conflicts"},
                {"label": "Minimum load (Eq 5)", "value": "minload"},
                {"label": "Core courses consume units", "value": "core"},
            ],
            value=["capacity", "units", "conflicts", "minload", "core"],
            inline=True, switch=True,
        ))], className="mb-3"),

        html.Hr(),
        dbc.Row([
            dbc.Col(dbc.Button("Execute Global Optimization (MILP)", id="admin-btn",
                               color="danger", n_clicks=0), width="auto"),
            dbc.Col(dbc.Button("Seed 250-student demo cohort", id="seed-btn",
                               color="secondary", outline=True, n_clicks=0), width="auto"),
            dbc.Col(dbc.Button("Clear submissions", id="clear-btn",
                               color="secondary", outline=True, n_clicks=0), width="auto"),
            dbc.Col(dbc.Button("Download assignments (CSV)", id="download-btn",
                               color="success", outline=True, n_clicks=0), width="auto"),
            dbc.Col(html.Div(id="portal-status", className="mt-2 text-muted"), width="auto"),
        ], className="g-2 mb-3"),

        dcc.Loading(html.Div(id="admin-results"), type="dot"),
        dcc.Download(id="assignment-download"),
    ]), className="shadow-sm")


app.layout = dbc.Container([
    dcc.Store(id="last-solution"),
    html.Div([
        html.H2("Course Enrollment Optimization Engine", className="mb-0 mt-4"),
        html.Div("IEOR · Phase 1 static elicitation · MILP backend (PuLP + CBC)",
                 className="text-muted mb-4"),
    ]),
    dbc.Tabs([
        dbc.Tab(student_terminal(), label="Student Terminal", tab_id="student"),
        dbc.Tab(admin_dashboard(), label="Admin Dashboard", tab_id="admin"),
    ], id="tabs", active_tab="student"),
    html.Div(className="mb-5"),
], fluid=False)


# ---------------------------------------------------------------------------
# Student terminal callbacks — elicitation only, no solver on this path
# ---------------------------------------------------------------------------
@app.callback(Output("rank-rows", "children"), Input("tabs", "active_tab"))
def render_rank_rows(_):
    return rank_rows()


@app.callback(
    [Output(f"rank-{i}", "value") for i in range(1, N_RANKS + 1)],
    Input("transcript-input", "value"),
    prevent_initial_call=True,
)
def reset_ranks_on_transcript_change(_transcript):
    """A transcript edit can invalidate an existing pick, so clear the ballot."""
    return [None] * N_RANKS


@app.callback(
    [Output(f"rank-{i}", "options") for i in range(1, N_RANKS + 1)],
    [Input(f"rank-{i}", "value") for i in range(1, N_RANKS + 1)],
    State("transcript-input", "value"),
)
def filter_rank_options(*args):
    """Offer each rank only the eligible courses not already chosen elsewhere.

    Prerequisite filtering happens here, at elicitation time — Eq 6 would drop
    an ineligible bid silently at solve time, which reads to the student as the
    system losing their preference.
    """
    picks, transcript = list(args[:N_RANKS]), args[N_RANKS] or []
    catalog = load_catalog(DEFAULT_YEAR, SEMESTER)
    eligible = sorted(catalog.eligible_courses(set(transcript)) - set(transcript))

    options = []
    for index in range(N_RANKS):
        taken = {pick for j, pick in enumerate(picks) if pick and j != index}
        options.append([
            {"label": f"{code}  ({catalog.units[code]}u · {catalog.courses[code].raw_time_slot})",
             "value": code}
            for code in eligible if code not in taken
        ])
    return options


@app.callback(
    Output("live-feedback", "children"),
    [Input(f"rank-{i}", "value") for i in range(1, N_RANKS + 1)],
    State("transcript-input", "value"),
)
def live_feedback(*args):
    """Show the consequences of the current ballot before it is submitted."""
    picks = [pick for pick in args[:N_RANKS] if pick]
    transcript = args[N_RANKS] or []
    catalog = load_catalog(DEFAULT_YEAR, SEMESTER)

    if not picks:
        eligible = catalog.eligible_courses(set(transcript)) - set(transcript)
        return dbc.Alert(
            f"{len(eligible)} of {len(catalog.electives)} electives are open to you "
            "with the transcript above.",
            color="light", className="border",
        )

    messages = []
    core_units = sum(catalog.units[c] for c in catalog.core)
    budget = 12 - core_units
    cheapest = sorted(catalog.units[c] for c in picks)
    fits, spent = 0, 0
    for cost in cheapest:
        if spent + cost > budget:
            break
        spent += cost
        fits += 1

    messages.append(dbc.Alert([
        html.Strong(f"{len(picks)} course(s) ranked. "),
        f"Core coursework uses {core_units}u of the 12u cap, leaving {budget}u. ",
        html.Br(),
        f"At most {fits} of your ranked courses can be held at once "
        f"({spent}u of {budget}u).",
    ], color="info" if fits >= min(3, len(picks)) else "warning"))

    conflicts = [
        (first, second) for first, second in catalog.conflicts
        if first in picks and second in picks
    ]
    if conflicts:
        messages.append(dbc.Alert([
            html.Strong("Schedule conflict — these cannot both be assigned: "),
            html.Ul([html.Li(f"{a} ({catalog.courses[a].raw_time_slot}) vs "
                             f"{b} ({catalog.courses[b].raw_time_slot})") for a, b in conflicts]),
            "Ranking both is still allowed; the solver will give you the higher one.",
        ], color="warning"))

    return messages


@app.callback(
    Output("student-msg", "children"),
    Input("submit-btn", "n_clicks"),
    [State("sid-input", "value"), State("program-input", "value"),
     State("graduating-input", "value"), State("transcript-input", "value")]
    + [State(f"rank-{i}", "value") for i in range(1, N_RANKS + 1)],
    prevent_initial_call=True,
)
def save_preferences(_clicks, sid, program, graduating, transcript, *ranks):
    """The entire student-side write path: validate, then one INSERT."""
    ranking = [course for course in ranks if course]
    if not (sid or "").strip():
        return dbc.Alert("Enter your student ID before submitting.", color="danger")
    if not ranking:
        return dbc.Alert("Rank at least one course before submitting.", color="danger")

    try:
        store.submit(
            sid=sid, program=program, ranking=ranking, completed=transcript or [],
            is_graduating=bool(graduating), term_year=ACTIVE_TERM, term_semester=SEMESTER,
        )
    except (ValueError, Exception) as error:  # surfaced, never swallowed
        return dbc.Alert(f"Submission failed: {error}", color="danger")

    ordered = ", ".join(f"{i + 1}. {course}" for i, course in enumerate(ranking))
    return dbc.Alert([
        html.Strong("Preferences recorded. "), ordered,
        html.Br(),
        html.Span("Written locally in a single row. Zero optimisation executed.",
                  className="small"),
    ], color="success")


# ---------------------------------------------------------------------------
# Admin dashboard callbacks — the only place the solver runs
# ---------------------------------------------------------------------------
@app.callback(
    Output("portal-status", "children"),
    [Input("seed-btn", "n_clicks"), Input("clear-btn", "n_clicks"),
     Input("submit-btn", "n_clicks"), Input("term-year", "value")],
)
def portal_status(seed_clicks, clear_clicks, _submit, year):
    year = year or DEFAULT_YEAR
    triggered = dash.callback_context.triggered_id

    if triggered == "seed-btn" and seed_clicks:
        catalog = load_catalog(year, SEMESTER)
        store.clear(term_year=year, term_semester=SEMESTER)
        store.seed(generate_cohort(catalog), term_year=year, term_semester=SEMESTER)
    elif triggered == "clear-btn" and clear_clicks:
        store.clear(term_year=year, term_semester=SEMESTER)

    count = store.count(term_year=year, term_semester=SEMESTER)
    message = f"{count} ballot(s) on file for {SEMESTER} {year}."
    if year != ACTIVE_TERM:
        # Real student submissions only land in the active term, so any other
        # term shows historical or seeded data only — say so, rather than let an
        # admin read an empty non-active term as "nobody enrolled".
        message += (f" Note: the active enrollment term is {SEMESTER} {ACTIVE_TERM}; "
                    "other terms show seeded/historical data only.")
    return message


@app.callback(
    [Output("admin-results", "children"), Output("last-solution", "data")],
    Input("admin-btn", "n_clicks"),
    [State("term-year", "value"), State("max-units", "value"), State("min-courses", "value"),
     State("senior-mult", "value"), State("quota-mode", "value"),
     State("constraint-toggles", "value")],
    prevent_initial_call=True,
)
def run_milp(_clicks, year, max_units, min_courses, senior_mult, quota_mode, toggles):
    """Execute the Section V solver over every ballot and render the outcome."""
    year = year or DEFAULT_YEAR
    toggles = toggles or []

    catalog = load_catalog(year, SEMESTER)
    students = store.load_students(term_year=year, term_semester=SEMESTER)
    if not students:
        return dbc.Alert(
            "No ballots on file. Seed the demo cohort or collect submissions first.",
            color="warning",
        ), None

    config = SolverConfig(
        max_units=max_units, min_courses=min_courses, senior_multiplier=senior_mult,
        quota_mode=quota_mode,
        enforce_capacity="capacity" in toggles,
        enforce_unit_cap="units" in toggles,
        enforce_conflicts="conflicts" in toggles,
        enforce_min_load="minload" in toggles,
        enforce_core_load="core" in toggles,
    )
    solution = solve_enrollment(students, catalog, config)
    summary = solution.summary()

    # CBC reports "Optimal" the moment it is within the relative gap tolerance,
    # not only when it has proven the exact optimum. Label it honestly: the
    # result is guaranteed within `gap_relative` of the true optimum and may be
    # exact, but we do not claim exactness. An exact solve (gap 0) shows "Optimal".
    if solution.is_optimal and config.gap_relative > 0:
        status_value = "Near-optimal"
        status_hint = (f"within {config.gap_relative:.1%} of optimum · "
                       f"{solution.n_variables} vars")
    else:
        status_value = solution.status
        status_hint = f"{solution.n_variables} vars · {solution.n_constraints} constraints"

    rows = [
        {"Student": outcome.sid, "Program": outcome.program,
         "Graduating": "Yes" if outcome.is_graduating else "",
         "Assigned": ", ".join(outcome.assigned) or "—",
         "Units": outcome.units, "Ranks received": ", ".join(map(str, outcome.ranks_received)) or "—",
         "Missed": ", ".join(outcome.missed) or "—"}
        for outcome in solution.students
    ]

    return html.Div([
        dbc.Row([
            dbc.Col(kpi_card("Status", status_value, status_hint,
                             PALETTE["good"] if solution.is_optimal else PALETTE["bad"]), md=2),
            dbc.Col(kpi_card("Solve time", f"{summary['solve_seconds']}s",
                             f"{summary['students']} students", PALETTE["primary"]), md=2),
            dbc.Col(kpi_card("Got 1st choice", f"{summary['pct_top_choice']}%",
                             "of the cohort", PALETTE["good"]), md=2),
            dbc.Col(kpi_card("Avg load", f"{summary['avg_courses']}",
                             f"{summary['avg_units']} units", PALETTE["accent"]), md=2),
            dbc.Col(kpi_card("Seats filled", f"{summary['seats_used']}",
                             "across all electives", PALETTE["primary"]), md=2),
            dbc.Col(kpi_card("Unmet demand", f"{summary['unmet_demand']}",
                             "ranked but unplaced", PALETTE["warn"]), md=2),
        ], className="g-2 mb-4"),

        *[dbc.Alert(warning, color="warning", className="py-2 small")
          for warning in solution.warnings],

        dbc.Row([
            dbc.Col(dcc.Graph(figure=_fill_figure(solution), config={"displayModeBar": False}), md=7),
            dbc.Col(dcc.Graph(figure=_rank_figure(solution), config={"displayModeBar": False}), md=5),
        ], className="mb-3"),

        html.H5("Per-course outcome"),
        dbc.Table.from_dataframe(_course_frame(solution), striped=True, bordered=False,
                                 hover=True, size="sm", responsive=True),

        html.H5("Assignments", className="mt-4"),
        dash.dash_table.DataTable(
            data=rows,
            columns=[{"name": c, "id": c} for c in rows[0]],
            page_size=15, filter_action="native", sort_action="native",
            style_cell={"fontSize": 13, "fontFamily": "system-ui", "textAlign": "left",
                        "padding": "6px"},
            style_header={"fontWeight": "bold", "backgroundColor": "#f6f7f9"},
            style_table={"overflowX": "auto"},
        ),
    ]), {"rows": rows, "year": year}


def _course_frame(solution) -> pd.DataFrame:
    return pd.DataFrame([
        {"Course": course.code, "Capacity": course.capacity, "Assigned": course.assigned,
         "Fill": f"{course.fill_rate:.0%}" if course.fill_rate is not None else "—",
         "MAnalytics": course.manalytics_assigned, "Reserved": course.reserved,
         "Ranked by": course.demand, "Unmet": course.unmet_demand}
        for course in solution.courses
    ])


def _fill_figure(solution) -> go.Figure:
    courses = sorted(solution.courses, key=lambda c: c.assigned, reverse=True)
    labels = [course.code for course in courses]
    figure = go.Figure()
    figure.add_bar(y=labels, x=[c.capacity or 0 for c in courses], orientation="h",
                   name="Capacity", marker_color="#dfe4ea")
    figure.add_bar(y=labels, x=[c.assigned for c in courses], orientation="h",
                   name="Assigned", marker_color=PALETTE["primary"])
    figure.update_layout(
        barmode="overlay", title="Seats assigned against capacity",
        height=380, margin=dict(l=10, r=10, t=44, b=10),
        yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.12),
        plot_bgcolor="white", font=dict(family="system-ui", size=12),
    )
    return figure


def _rank_figure(solution) -> go.Figure:
    """How many students got a course at each preference position."""
    counts = {rank: 0 for rank in range(1, N_RANKS + 1)}
    for outcome in solution.students:
        for rank in outcome.ranks_received:
            if rank in counts:
                counts[rank] += 1
    figure = go.Figure(go.Bar(
        x=[f"Rank {rank}" for rank in counts], y=list(counts.values()),
        marker_color=[PALETTE["good"], "#4aa96c", "#8fbf6a", PALETTE["warn"], "#d98b4a"],
    ))
    figure.update_layout(
        title="Assignments granted by preference position",
        height=380, margin=dict(l=10, r=10, t=44, b=10),
        plot_bgcolor="white", font=dict(family="system-ui", size=12),
    )
    return figure


@app.callback(
    Output("assignment-download", "data"),
    Input("download-btn", "n_clicks"),
    State("last-solution", "data"),
    prevent_initial_call=True,
)
def download_assignments(_clicks, payload):
    if not payload or not payload.get("rows"):
        return no_update
    buffer = io.StringIO()
    pd.DataFrame(payload["rows"]).to_csv(buffer, index=False)
    year = payload.get("year", ACTIVE_TERM)
    return dict(content=buffer.getvalue(), filename=f"ceoe_assignments_{SEMESTER}_{year}.csv")


if __name__ == "__main__":
    app.run(debug=True, port=8050)
