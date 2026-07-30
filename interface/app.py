from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR / "result"
ACCENT = "#0F766E"
COLORS = ["#0F766E", "#2563EB", "#D97706", "#BE123C", "#7C3AED", "#475569"]
RADAR_FILLS = [
    "rgba(15,118,110,0.14)",
    "rgba(37,99,235,0.14)",
    "rgba(217,119,6,0.14)",
    "rgba(190,18,60,0.14)",
    "rgba(124,58,237,0.14)",
    "rgba(71,85,105,0.14)",
]


st.set_page_config(page_title="PhysArena Results", page_icon="PA", layout="wide")


def clean_name(value: object) -> str:
    return str(value).replace("_", " ").strip().title()


def style_app() -> None:
    st.markdown(
        """
        <style>
          .stApp { background: #f6f8fb; color: #172033; -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
          [data-testid="stHeader"] { display: none; }
          .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
          [data-testid="stMainBlockContainer"] { overflow-x: hidden; }
          h1, h2, h3 { color: #172033 !important; letter-spacing: 0; }
          [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
          [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
          [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
          [data-testid="stMain"] label { color: #273449 !important; }
          [data-testid="stMain"] a { color: #0f766e !important; }
          .eyebrow { color: #0f766e; font-size: .77rem; font-weight: 750; text-transform: uppercase; }
          .hero-title { color: #172033; font-size: 2.25rem; line-height: 1.2; font-weight: 760; margin: .15rem 0 .25rem; }
          .hero-subtitle { color: #475569; font-size: 1rem; font-weight: 520; margin: 0 0 1.4rem; }
          .task-summary { color: #273449; border-left: 4px solid #0f766e; padding: .2rem 0 .2rem .8rem; margin-bottom: 1.2rem; }
          div[data-testid="stMetric"] { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 7px; padding: .75rem .9rem; }
          div[data-testid="stMetricLabel"] p { color: #334155 !important; font-size: .9rem; font-weight: 700; }
          div[data-testid="stMetricValue"] { color: #0f172a; font-size: 1.75rem; font-weight: 760; font-variant-numeric: tabular-nums; }
          div[data-testid="stMetricDelta"], div[data-testid="stMetricDelta"] * { color: #047857 !important; font-size: .84rem; font-weight: 700; }
          [data-testid="stDataFrame"] { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; }
          [data-testid="stDataFrame"] * { font-variant-numeric: tabular-nums; }
          [data-testid="stMain"] [data-baseweb="select"] > div { background: #ffffff !important; border-color: #94a3b8 !important; }
          [data-testid="stMain"] [data-baseweb="select"] input,
          [data-testid="stMain"] [data-baseweb="select"] span { color: #172033 !important; -webkit-text-fill-color: #172033 !important; }
          [data-testid="stMain"] [data-testid="stMultiSelect"] [data-baseweb="tag"] {
            background: #dbeafe !important; border: 1px solid #2563eb !important; color: #1e3a8a !important;
          }
          [data-testid="stMain"] [data-testid="stMultiSelect"] [data-baseweb="tag"] * {
            color: #1e3a8a !important; -webkit-text-fill-color: #1e3a8a !important;
          }
          [data-testid="stSegmentedControl"], [data-testid="stSegmentedControl"] [role="radiogroup"] {
            background: #ffffff !important; color-scheme: light;
          }
          [data-testid="stSegmentedControl"] button, [data-testid="stSegmentedControl"] [role="radio"] {
            background: #ffffff !important; border-color: #94a3b8 !important;
            color: #273449 !important; -webkit-text-fill-color: #273449 !important;
          }
          [data-testid="stSegmentedControl"] button *, [data-testid="stSegmentedControl"] [role="radio"] * {
            color: #273449 !important; -webkit-text-fill-color: #273449 !important;
          }
          [data-testid="stSegmentedControl"] button[aria-checked="true"],
          [data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"] {
            background: #0f766e !important; border-color: #0f766e !important;
          }
          [data-testid="stSegmentedControl"] button[aria-checked="true"] *,
          [data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"] * {
            color: #ffffff !important; -webkit-text-fill-color: #ffffff !important;
          }
          [data-testid="stMain"] [data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"] p {
            color: #ffffff !important; -webkit-text-fill-color: #ffffff !important;
          }
          [data-testid="stMain"] [role="radiogroup"][aria-label="Dimension group"] {
            background: transparent !important; color-scheme: light;
          }
          [data-testid="stMain"] [role="radiogroup"][aria-label="Dimension group"] button[role="radio"] {
            background: #ffffff !important; border: 1px solid #94a3b8 !important;
            color: #273449 !important; -webkit-text-fill-color: #273449 !important;
          }
          [data-testid="stMain"] [role="radiogroup"][aria-label="Dimension group"] button[role="radio"] * {
            color: #273449 !important; -webkit-text-fill-color: #273449 !important;
          }
          [data-testid="stMain"] [role="radiogroup"][aria-label="Dimension group"] button[role="radio"][aria-checked="true"] {
            background: #0f766e !important; border-color: #0f766e !important;
          }
          [data-testid="stMain"] [role="radiogroup"][aria-label="Dimension group"] button[role="radio"][aria-checked="true"] * {
            color: #ffffff !important; -webkit-text-fill-color: #ffffff !important;
          }
          [data-testid="stMain"] [role="radiogroup"][aria-label="Dimension group"] [role="radio"][aria-checked="true"] p {
            color: #ffffff !important; -webkit-text-fill-color: #ffffff !important;
          }
          div[data-testid="stTabs"] [role="tab"], div[data-testid="stTabs"] [role="tab"] * {
            color: #334155 !important; font-weight: 700;
          }
          div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
          div[data-testid="stTabs"] [role="tab"][aria-selected="true"] * { color: #be123c !important; }
          [data-testid="stMain"] [data-testid="stAlert"] p { color: #172033 !important; }
          .source-note { color: #475569; font-size: .8rem; font-weight: 520; margin-top: .4rem; }
          .study-note { background: #fff7ed; border: 1px solid #fdba74; border-left: 4px solid #c2410c; color: #7c2d12; border-radius: 6px; padding: .7rem .85rem; margin: .2rem 0 1.2rem; }
          .metadata-line { color: #475569; font-size: .86rem; margin: .25rem 0; }
          [data-testid="stSidebar"] { background: #242731; }
          [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
          [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
          [data-testid="stSidebar"] span { color: #f8fafc !important; }
          [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #e2e8f0 !important; }
          [data-testid="stSidebar"] [data-baseweb="select"] > div { background: #181c25 !important; border-color: #64748b !important; }
          [data-testid="stSidebar"] [data-baseweb="select"] input,
          [data-testid="stSidebar"] [data-baseweb="select"] span,
          [data-testid="stSidebar"] [data-baseweb="select"] svg {
            color: #f8fafc !important; fill: #f8fafc !important; -webkit-text-fill-color: #f8fafc !important;
          }
          @media (max-width: 1200px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
              flex-wrap: wrap;
            }
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
              flex: 1 1 min(100%, 30rem) !important; min-width: 0 !important; width: 100% !important;
            }
          }
          @media (max-width: 700px) {
            .hero-title { font-size: 1.75rem; }
            .block-container { padding-top: 1rem; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_experiment(experiment_id: str):
    base = RESULTS_DIR / experiment_id
    config = load_json(base / "benchmark.json")
    score_dir = base / "final score"
    scores = pd.read_csv(score_dir / "final_score.csv")
    scores["agent"] = scores["agent"].astype(str)
    scores = scores.sort_values("final_score", ascending=False).reset_index(drop=True)
    scores.insert(0, "rank", range(1, len(scores) + 1))

    breakdown = pd.read_csv(score_dir / "final_breakdown.csv").set_index("dimension").T.reset_index()
    breakdown = breakdown.rename(columns={"index": "agent"})
    breakdown["agent"] = breakdown["agent"].astype(str)

    objective_path = score_dir / "per_run_objective.csv"
    judge_path = score_dir / "per_run_ai_judge.csv"
    runs = pd.read_csv(objective_path) if objective_path.exists() else pd.DataFrame()
    if not runs.empty and judge_path.exists():
        judge = pd.read_csv(judge_path)
        join_keys = [key for key in ["agent", "run", "level"] if key in runs.columns and key in judge.columns]
        runs = runs.merge(judge, on=join_keys, how="left", suffixes=("", "_judge"))
    return config, scores, breakdown, runs


def dimension_frame(config: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Dimension": item["label"],
                "Track": item["track"],
                "Weight": f'{item["weight"]}%',
                "Raw scale": item["raw_scale"],
                "What is compared": item["description"],
            }
            for item in config["dimensions"]
        ]
    )


def normalized_breakdown(config: dict[str, Any], breakdown: pd.DataFrame) -> pd.DataFrame:
    result = breakdown.copy()
    for item in config["dimensions"]:
        key = item["key"]
        if key in result:
            values = pd.to_numeric(result[key], errors="coerce").fillna(0)
            result[key] = (values / float(item["raw_max"]) * 100).clip(0, 100)
    return result


def run_uncertainty(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame()
    rows = []
    for agent, group in runs.groupby("agent"):
        row: dict[str, Any] = {"Agent": clean_name(agent), "Runs": len(group)}
        for key, label in [
            ("accuracy", "Accuracy"),
            ("classification_score", "Classification"),
            ("dedx_score", "dE/dx"),
        ]:
            values = pd.to_numeric(group.get(key), errors="coerce").dropna()
            mean = float(values.mean()) if len(values) else float("nan")
            ci = float(1.96 * values.std(ddof=1) / len(values) ** 0.5) if len(values) > 1 else float("nan")
            row[f"{label} mean"] = mean
            row[f"{label} 95% CI"] = ci
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Classification mean", ascending=False).reset_index(drop=True)


def score_sensitivity(config: dict[str, Any], scores: pd.DataFrame, normalized: pd.DataFrame) -> pd.DataFrame:
    cost_dimension = next((item for item in config["dimensions"] if item["key"] == "cost_score"), None)
    cost_weight = float(cost_dimension["weight"]) if cost_dimension else 0.0
    cost_map = normalized.set_index("agent").get("cost_score", pd.Series(dtype=float))
    rows = []
    for _, row in scores.iterrows():
        cost_score = float(cost_map.get(row.agent, 0.0))
        without_cost = (
            (float(row.final_score) - cost_score * cost_weight / 100) / (1 - cost_weight / 100)
            if 0 < cost_weight < 100
            else float(row.final_score)
        )
        rows.append({"agent": row.agent, "Published score": float(row.final_score), "Without cost": without_cost})
    result = pd.DataFrame(rows)
    result["Published rank"] = result["Published score"].rank(method="min", ascending=False).astype(int)
    result["Without-cost rank"] = result["Without cost"].rank(method="min", ascending=False).astype(int)
    return result.sort_values("Published rank")


def dimension_effectiveness(config: dict[str, Any], normalized: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in config["dimensions"]:
        key = item["key"]
        if key not in normalized:
            continue
        values = pd.to_numeric(normalized[key], errors="coerce").dropna()
        spread = float(values.max() - values.min()) if len(values) else 0.0
        rows.append(
            {
                "Dimension": item["label"],
                "Track": item["track"],
                "Weight": float(item["weight"]),
                "Observed spread": spread,
                "Final-score swing": spread * float(item["weight"]) / 100,
            }
        )
    return pd.DataFrame(rows).sort_values("Final-score swing", ascending=False).reset_index(drop=True)


def display_radar(config: dict[str, Any], breakdown: pd.DataFrame, agents: list[str], keys: list[str]) -> None:
    label_map = {item["key"]: item["label"] for item in config["dimensions"]}
    selected = breakdown[breakdown.agent.isin(agents)]
    figure = go.Figure()
    for trace_index, (_, row) in enumerate(selected.iterrows()):
        values = [float(row.get(key, 0) or 0) for key in keys]
        labels = [label_map[key] for key in keys]
        color_index = trace_index % len(COLORS)
        figure.add_trace(
            go.Scatterpolar(
                r=values + values[:1],
                theta=labels + labels[:1],
                fill="toself",
                fillcolor=RADAR_FILLS[color_index],
                name=clean_name(row["agent"]),
                line={"color": COLORS[color_index], "width": 3},
                marker={"size": 7, "color": COLORS[color_index]},
                hovertemplate="%{theta}<br><b>%{r:.1f} / 100</b><extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        polar={
            "bgcolor": "#ffffff",
            "radialaxis": {"range": [0, 100], "tickvals": [20, 40, 60, 80, 100], "tickfont": {"size": 12, "color": "#475569"}, "gridcolor": "#d7dee8"},
            "angularaxis": {"tickfont": {"size": 13, "color": "#172033"}, "gridcolor": "#e2e8f0"},
        },
        height=620 if len(keys) > 8 else 520,
        margin={"l": 100, "r": 100, "t": 45, "b": 75},
        paper_bgcolor="white",
        font={"family": "Arial, sans-serif", "size": 14, "color": "#172033"},
        legend={"orientation": "h", "y": -0.12, "x": 0.5, "xanchor": "center", "font": {"size": 14, "color": "#172033"}},
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True})


def render_run_records(runs: pd.DataFrame) -> None:
    if runs.empty:
        st.info("Per-run score files have not been added for this release.")
        return
    agent_options = sorted(runs["agent"].dropna().astype(str).unique())
    level_options = sorted(pd.to_numeric(runs.get("level"), errors="coerce").dropna().astype(int).unique())
    filter_agent, filter_level = st.columns([1.3, 1])
    with filter_agent:
        selected_agents = st.multiselect("Agents", agent_options, default=agent_options, format_func=clean_name)
    with filter_level:
        selected_levels = st.multiselect("Prompt levels", level_options, default=level_options, format_func=lambda value: f"Level {value}")

    visible = runs[runs.agent.isin(selected_agents)].copy()
    if "level" in visible:
        visible = visible[pd.to_numeric(visible.level, errors="coerce").isin(selected_levels)]
    view = st.segmented_control("Run table", ["Summary", "Full details"], default="Summary", selection_mode="single")
    summary_columns = ["agent", "level", "rep", "ver", "classification_score", "dedx_score", "accuracy"]
    detail_columns = [
        "agent", "level", "rep", "run", "ver", "classification_score", "dedx_score",
        "physics_score", "self_assessment_score", "accuracy", "macro_f1", "elapsed", "cost_cny",
    ]
    columns = summary_columns if view == "Summary" else detail_columns
    visible = visible[[column for column in columns if column in visible]].sort_values(["agent", "level", "rep"])
    names = {
        "agent": "Agent", "level": "Prompt level", "rep": "Repeat", "run": "Run", "ver": "Valid",
        "classification_score": "Classification", "dedx_score": "dE/dx", "physics_score": "Physics",
        "self_assessment_score": "Self-assessment", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
        "elapsed": "Elapsed (s)", "cost_cny": "Cost (CNY)",
    }
    visible = visible.rename(columns=names)
    if "Agent" in visible:
        visible["Agent"] = visible["Agent"].map(clean_name)
    st.dataframe(
        visible,
        hide_index=True,
        width="stretch",
        height=520,
        column_config={
            column: st.column_config.NumberColumn(format="%.2f")
            for column in ["Classification", "dE/dx", "Physics", "Self-assessment", "Elapsed (s)", "Cost (CNY)"]
            if column in visible
        },
    )
    st.markdown('<div class="source-note">Each agent has three repeats at each of three prompt-specificity levels.</div>', unsafe_allow_html=True)


style_app()
experiment_ids = sorted(path.parent.name for path in RESULTS_DIR.glob("*/benchmark.json"))
if not experiment_ids:
    st.error("No benchmark releases were found under interface/result.")
    st.stop()

with st.sidebar:
    st.markdown("### PhysArena")
    experiment_id = st.selectbox(
        "Benchmark release",
        experiment_ids,
        format_func=lambda value: load_json(RESULTS_DIR / value / "benchmark.json")["name"],
    )
    st.caption("Formal experiment results")
    developer_url = os.environ.get("PHYSARENA_DEVELOPER_URL", "https://physarena-developer.onrender.com")
    st.link_button("Developer workspace", developer_url, width="stretch")

config, scores, breakdown, runs = load_experiment(experiment_id)
normalized = normalized_breakdown(config, breakdown)
agents = scores.agent.tolist()
label_map = {item["key"]: item["label"] for item in config["dimensions"]}

st.markdown(f'<div class="eyebrow">{config["category"]}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-title">{config["name"]}</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="hero-subtitle">{config["task_type"]} &middot; {len(agents)} agents &middot; {len(runs)} recorded runs</div>',
    unsafe_allow_html=True,
)
st.markdown(f'<div class="task-summary">{config["description"]}</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="study-note"><strong>Exploratory evidence.</strong> This release evaluates one formal task. '
    'Scores and ranks describe this protocol only and should not be read as a general Agent capability ranking.</div>',
    unsafe_allow_html=True,
)

top_agent = scores.iloc[0]
elapsed = pd.to_numeric(runs.get("elapsed"), errors="coerce") if not runs.empty else pd.Series(dtype=float)
valid_runs = int(pd.Series(runs.get("ver", False)).fillna(False).astype(bool).sum()) if not runs.empty else 0
uncertainty = run_uncertainty(runs)
top_uncertainty = uncertainty[uncertainty["Agent"] == clean_name(top_agent.agent)] if not uncertainty.empty else pd.DataFrame()
top_ci = float(top_uncertainty.iloc[0]["Classification 95% CI"]) if not top_uncertainty.empty else float("nan")
metric_left, metric_right = st.columns(2)
metric_left.metric("Composite leader", clean_name(top_agent.agent))
metric_right.metric("Published score", f"{float(top_agent.final_score):.2f} / 100")
metric_left_2, metric_right_2 = st.columns(2)
metric_left_2.metric("Recorded valid runs", f"{valid_runs} / {len(runs)}")
metric_right_2.metric(
    "Leader classification uncertainty",
    f"±{top_ci:.2f}" if pd.notna(top_ci) else "N/A",
    help="95% confidence interval across recorded runs only; it does not include test-sample uncertainty.",
)

tab_leaderboard, tab_scores, tab_reliability, tab_runs, tab_method = st.tabs(
    ["Leaderboard", "Dimensions", "Reliability", "Run records", "Methodology"]
)

with tab_leaderboard:
    left, right = st.columns([2.1, 1], gap="large")
    with left:
        st.subheader("Leaderboard")
        table = scores[["rank", "agent", "final_score"]].copy()
        table["agent"] = table.agent.map(clean_name)
        table = table.rename(columns={"rank": "Rank", "agent": "Agent", "final_score": "Overall score"})
        st.dataframe(table, hide_index=True, width="stretch", column_config={"Overall score": st.column_config.NumberColumn(format="%.2f / 100")})
        st.markdown('<div class="source-note">Composite score combines the Objective track (70%) and AI-judge track (30%). Rank sensitivity is reported separately.</div>', unsafe_allow_html=True)
    with right:
        st.subheader("Score distribution")
        chart_scores = scores.sort_values("final_score").copy()
        chart_scores["Agent"] = chart_scores.agent.map(clean_name)
        figure = px.bar(chart_scores, x="final_score", y="Agent", orientation="h", text_auto=".2f")
        figure.update_traces(
            width=0.35,
            marker_color=ACCENT,
            textposition="outside",
            textfont={"size": 15, "color": "#0f172a"},
            cliponaxis=False,
        )
        figure.update_layout(xaxis_range=[0, 105], xaxis_title=None, yaxis_title=None, showlegend=False, margin={"l": 10, "r": 45, "t": 10, "b": 10}, paper_bgcolor="white", plot_bgcolor="white", font={"family": "Arial, sans-serif", "size": 14, "color": "#172033"})
        figure.update_xaxes(tickfont={"color": "#172033", "size": 13}, gridcolor="#d7dee8", zerolinecolor="#94a3b8")
        figure.update_yaxes(tickfont={"color": "#172033", "size": 14}, automargin=True)
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True})

with tab_scores:
    st.subheader("Scoring framework")
    st.dataframe(dimension_frame(config), hide_index=True, width="stretch", height=520)
    st.markdown('<div class="source-note">Every dimension is normalized to 100 before its stated weight is applied.</div>', unsafe_allow_html=True)
    st.divider()
    selected_agents = st.multiselect("Compare agents", agents, default=agents[: min(3, len(agents))], format_func=clean_name)
    if not selected_agents:
        st.info("Select at least one agent to inspect scoring details.")
    else:
        dimension_group = st.segmented_control("Dimension group", ["Objective", "AI judge", "All dimensions"], default="Objective", selection_mode="single")
        keys = [
            item["key"]
            for item in config["dimensions"]
            if item["key"] in normalized.columns and (dimension_group == "All dimensions" or item["track"] == dimension_group)
        ]
        st.subheader("Multidimensional score radar")
        display_radar(config, normalized, selected_agents, keys)

        st.subheader("Agent dimension scores")
        score_table = normalized[normalized.agent.isin(selected_agents)].set_index("agent")[keys].T
        score_table.index = [label_map[key] for key in score_table.index]
        score_table.columns = [clean_name(column) for column in score_table.columns]
        score_table.index.name = "Dimension"
        st.dataframe(score_table, width="stretch", height=min(600, 56 + 36 * len(score_table)), column_config={column: st.column_config.NumberColumn(format="%.1f / 100") for column in score_table.columns})

        st.subheader("Dimension comparison")
        long_scores = normalized[normalized.agent.isin(selected_agents)].melt(id_vars="agent", value_vars=keys, var_name="dimension", value_name="score")
        long_scores["dimension"] = long_scores.dimension.map(label_map)
        long_scores["agent"] = long_scores.agent.map(clean_name)
        figure = px.bar(long_scores, x="score", y="dimension", color="agent", barmode="group", orientation="h", text_auto=".1f", color_discrete_sequence=COLORS)
        figure.update_traces(textfont={"size": 13, "color": "#172033"}, textposition="outside", cliponaxis=False, hovertemplate="%{y}<br><b>%{x:.1f} / 100</b><extra>%{fullData.name}</extra>")
        figure.update_layout(height=max(450, 56 * len(keys)), xaxis_range=[0, 108], xaxis_title="Normalized score / 100", yaxis_title=None, legend_title=None, margin={"l": 15, "r": 55, "t": 20, "b": 25}, paper_bgcolor="white", plot_bgcolor="white", font={"family": "Arial, sans-serif", "size": 14, "color": "#172033"})
        figure.update_xaxes(tickfont={"color": "#172033", "size": 13}, title_font={"color": "#172033"}, gridcolor="#d7dee8", zerolinecolor="#94a3b8")
        figure.update_yaxes(tickfont={"color": "#172033", "size": 14}, automargin=True)
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True})

with tab_reliability:
    st.subheader("Run-level uncertainty")
    if uncertainty.empty:
        st.info("Per-run results are required for uncertainty analysis.")
    else:
        st.dataframe(
            uncertainty,
            hide_index=True,
            width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="%.3f")
                for column in uncertainty.columns
                if column not in {"Agent", "Runs"}
            },
        )
        st.markdown('<div class="source-note">Intervals measure variation across repeated runs only. They do not include uncertainty from resampling evaluation events.</div>', unsafe_allow_html=True)

    st.subheader("Composite-score sensitivity")
    sensitivity = score_sensitivity(config, scores, normalized)
    sensitivity_display = sensitivity.copy()
    sensitivity_display["Agent"] = sensitivity_display.pop("agent").map(clean_name)
    sensitivity_display = sensitivity_display[
        ["Agent", "Published rank", "Published score", "Without-cost rank", "Without cost"]
    ]
    st.dataframe(
        sensitivity_display,
        hide_index=True,
        width="stretch",
        column_config={
            "Published score": st.column_config.NumberColumn(format="%.2f / 100"),
            "Without cost": st.column_config.NumberColumn(format="%.2f / 100"),
        },
    )
    st.markdown('<div class="source-note">Without-cost scores remove the 10% cost contribution and re-normalize the remaining dimensions to 100.</div>', unsafe_allow_html=True)

    if not runs.empty and "cost_cny" in runs:
        cost_mean = runs.groupby("agent", as_index=False)["cost_cny"].mean()
        quality_cost = sensitivity.merge(cost_mean, on="agent", how="left")
        quality_cost["Agent"] = quality_cost.agent.map(clean_name)
        figure = px.scatter(
            quality_cost,
            x="cost_cny",
            y="Without cost",
            text="Agent",
            color="Agent",
            color_discrete_sequence=COLORS,
            labels={"cost_cny": "Mean recorded cost (CNY / run)", "Without cost": "Scientific score excluding cost"},
        )
        figure.update_traces(marker={"size": 14}, textposition="top center")
        figure.update_layout(height=430, showlegend=False, paper_bgcolor="white", plot_bgcolor="white", margin={"l": 10, "r": 20, "t": 30, "b": 20}, font={"family": "Arial, sans-serif", "color": "#172033"})
        figure.update_xaxes(gridcolor="#d7dee8")
        figure.update_yaxes(range=[0, 100], gridcolor="#d7dee8")
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True})

    st.subheader("Prompt-level trend")
    metric_options = {
        "Classification score": "classification_score",
        "dE/dx score": "dedx_score",
        "Accuracy": "accuracy",
        "Recorded cost": "cost_cny",
    }
    selected_metric = st.selectbox("Metric", list(metric_options))
    metric_key = metric_options[selected_metric]
    if not runs.empty and metric_key in runs:
        prompt_data = runs.groupby(["agent", "level"], as_index=False)[metric_key].mean()
        prompt_data["Agent"] = prompt_data.agent.map(clean_name)
        figure = px.line(prompt_data, x="level", y=metric_key, color="Agent", markers=True, color_discrete_sequence=COLORS)
        figure.update_layout(height=430, xaxis_title="Prompt level", yaxis_title=selected_metric, legend_title=None, paper_bgcolor="white", plot_bgcolor="white", margin={"l": 10, "r": 20, "t": 20, "b": 20}, font={"family": "Arial, sans-serif", "color": "#172033"})
        figure.update_xaxes(tickmode="array", tickvals=sorted(prompt_data.level.unique()), gridcolor="#d7dee8")
        figure.update_yaxes(gridcolor="#d7dee8")
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True})

    st.subheader("Observed dimension influence")
    influence = dimension_effectiveness(config, normalized)
    st.dataframe(
        influence,
        hide_index=True,
        width="stretch",
        column_config={
            "Weight": st.column_config.NumberColumn(format="%.0f%%"),
            "Observed spread": st.column_config.NumberColumn(format="%.2f"),
            "Final-score swing": st.column_config.NumberColumn(format="%.2f points"),
        },
    )

with tab_runs:
    render_run_records(runs)

with tab_method:
    st.subheader("Release metadata")
    metadata = pd.DataFrame(
        [
            {"Field": "Status", "Value": str(config.get("status", "Not recorded"))},
            {"Field": "Version", "Value": str(config.get("version", "Not recorded"))},
            {"Field": "Evaluation period", "Value": str(config.get("evaluation_period", "Not recorded"))},
            {"Field": "Protocol", "Value": f'{config.get("prompt_levels", "?")} prompt levels × {config.get("repeats_per_level", "?")} repeats'},
        ]
    )
    st.dataframe(metadata, hide_index=True, width="stretch")

    dataset = config.get("dataset") or {}
    if dataset:
        st.subheader("Dataset")
        dataset_rows = [{"Field": clean_name(key), "Value": str(value)} for key, value in dataset.items()]
        st.dataframe(pd.DataFrame(dataset_rows), hide_index=True, width="stretch")

    configured_agents = config.get("agents") or []
    if configured_agents:
        st.subheader("Agent and model records")
        agent_table = pd.DataFrame(configured_agents).rename(columns={"name": "Agent", "model": "Model record"})
        agent_table["Agent"] = agent_table["Agent"].map(clean_name)
        st.dataframe(agent_table, hide_index=True, width="stretch")

    st.subheader("Known limitations")
    for limitation in config.get("limitations", []):
        st.markdown(f"- {limitation}")
