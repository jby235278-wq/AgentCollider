from __future__ import annotations

import json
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
          div[data-testid="stTabs"] [role="tab"], div[data-testid="stTabs"] [role="tab"] * {
            color: #334155 !important; font-weight: 700;
          }
          div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
          div[data-testid="stTabs"] [role="tab"][aria-selected="true"] * { color: #be123c !important; }
          [data-testid="stMain"] [data-testid="stAlert"] p { color: #172033 !important; }
          .source-note { color: #475569; font-size: .8rem; font-weight: 520; margin-top: .4rem; }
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
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def project_label(experiment_id: str) -> str:
    config = load_json(RESULTS_DIR / experiment_id / "benchmark.json")
    release = config.get("release", "Benchmark")
    return f"{release} - {config['name']}"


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
    columns = [
        "agent", "level", "rep", "run", "ver", "classification_score", "dedx_score",
        "physics_score", "self_assessment_score", "accuracy", "macro_f1", "elapsed", "cost_cny",
    ]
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
        "Benchmark project",
        experiment_ids,
        format_func=project_label,
    )
    selected_config = load_json(RESULTS_DIR / experiment_id / "benchmark.json")
    st.caption(selected_config.get("release", "Benchmark results"))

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

top_agent = scores.iloc[0]
mean_score = float(scores.final_score.mean())
elapsed = pd.to_numeric(runs.get("elapsed"), errors="coerce") if not runs.empty else pd.Series(dtype=float)
fastest_index = elapsed.idxmin() if elapsed.notna().any() else None
metric_1, metric_2, metric_3, metric_4 = st.columns(4)
metric_1.metric("Leading agent", clean_name(top_agent.agent), f"{top_agent.final_score:.2f} score")
metric_2.metric("Mean score", f"{mean_score:.2f}", "across ranked agents")
metric_3.metric("Recorded runs", len(runs), f"{len(agents)} agents")
if fastest_index is not None:
    fastest = runs.loc[fastest_index]
    metric_4.metric("Fastest completed run", f"{float(fastest.elapsed):.1f}s", clean_name(fastest.agent))
else:
    metric_4.metric("Fastest completed run", "N/A")

tab_leaderboard, tab_scores, tab_runs = st.tabs(["Leaderboard", "Score analysis", "Run records"])

with tab_leaderboard:
    left, right = st.columns([2.1, 1], gap="large")
    with left:
        st.subheader("Leaderboard")
        table = scores[["rank", "agent", "final_score"]].copy()
        table["agent"] = table.agent.map(clean_name)
        table = table.rename(columns={"rank": "Rank", "agent": "Agent", "final_score": "Overall score"})
        st.dataframe(table, hide_index=True, width="stretch", column_config={"Overall score": st.column_config.NumberColumn(format="%.2f / 100")})
        st.markdown('<div class="source-note">Overall score combines the Objective track (70%) and AI-judge track (30%).</div>', unsafe_allow_html=True)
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
        dimension_group = st.segmented_control("Dimension group", ["All dimensions", "Objective", "AI judge"], default="All dimensions", selection_mode="single")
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

with tab_runs:
    render_run_records(runs)
