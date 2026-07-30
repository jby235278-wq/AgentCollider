from __future__ import annotations

import hmac
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
WORKSPACE = APP_DIR.parent
sys.path.insert(0, str(WORKSPACE))

from PhysAgentBench.runner import (  # noqa: E402
    DEFAULT_SCORE_WEIGHTS,
    agent_status,
    get_job_status,
    list_batches,
    load_batch,
    new_batch_dir,
    save_batch_metadata,
    start_batch_job,
)


DIMENSION_LABELS = {
    "classification_score": "Classification quality",
    "dedx_score": "dE/dx estimation",
    "physics_score": "Physics plausibility",
    "self_assessment_score": "Self-assessment calibration",
    "accuracy": "Accuracy",
    "coverage": "Prediction coverage",
    "output_validity": "Output validity",
    "artifacts": "Required artifacts",
}


st.set_page_config(page_title="PhysArena Developer", page_icon="PA", layout="wide", initial_sidebar_state="expanded")

PUBLIC_RESULTS_URL = os.environ.get("PHYSARENA_PUBLIC_URL", "https://physarena.onrender.com")


def require_developer_access() -> None:
    configured_password = os.environ.get("PHYSARENA_DEV_PASSWORD", "")
    if not configured_password:
        st.error("Developer access is not configured. Set PHYSARENA_DEV_PASSWORD on the server.")
        st.link_button("Open public results", PUBLIC_RESULTS_URL, width="stretch")
        st.stop()
    if st.session_state.get("developer_authenticated"):
        return

    st.markdown("### Developer access")
    st.caption("Sign in to run Agents and inspect private benchmark jobs.")
    with st.form("developer_login"):
        password = st.text_input("Access password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    st.link_button("Open public results", PUBLIC_RESULTS_URL, width="stretch")
    if submitted:
        if hmac.compare_digest(password, configured_password):
            st.session_state["developer_authenticated"] = True
            st.rerun()
        st.error("Incorrect access password.")
    st.stop()


def apply_styles() -> None:
    st.markdown(
        """
        <style>
          .stApp { background: #f5f7fa; color: #111827; }
          [data-testid="stHeader"] { display: none; }
          .block-container { max-width: 1420px; padding-top: 2rem; padding-bottom: 3rem; }
          h1, h2, h3, h4 { color: #111827 !important; letter-spacing: 0; }
          h3 { font-size: 1.35rem !important; line-height: 1.35; margin-bottom: .35rem !important; }
          p, li, span, label { color: #1f2937; }
          .product { font-size: 1.7rem; line-height: 1.25; font-weight: 760; color: #111827; margin: 0; }
          .subtitle { color: #475569; margin: .35rem 0 1.25rem; }
          [data-testid="stSidebar"] { background: #242731; }
          [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
          [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
          [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
          [data-testid="stSidebar"] span { color: #f8fafc !important; }
          [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
          [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #f8fafc !important; }
          [data-testid="stSidebar"] [role="combobox"] { color: #f8fafc !important; -webkit-text-fill-color: #f8fafc !important; }
          [data-testid="stSidebar"] [data-testid="stTextInput"] input,
          [data-testid="stSidebar"] [data-testid="stNumberInput"] input { color: #111827 !important; }
          [data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder { color: #64748b !important; opacity: 1; }
          div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stMetric"] {
            background: #fff; border-color: #cbd5e1 !important; border-radius: 6px;
          }
          div[data-testid="stMetric"] { padding: .65rem .8rem; }
          div[data-testid="stMetricLabel"] p, [data-testid="stWidgetLabel"] p { color: #334155 !important; font-weight: 700; }
          div[data-testid="stMetricValue"] { color: #0f172a; font-variant-numeric: tabular-nums; }
          [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input,
          [data-testid="stNumberInput"] input { background: #fff !important; color: #111827 !important; }
          [data-testid="stTextArea"] textarea { font-family: Consolas, monospace; font-size: .9rem; line-height: 1.5; }
          [data-testid="stDataFrame"], [data-testid="stFileUploader"] section { background: #fff; border-color: #94a3b8; }
          [data-testid="stFileUploaderDropzone"] { min-height: 3.25rem; padding: .45rem .7rem !important; }
          [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
          [data-testid="stFileUploader"] section * { color: #1f2937 !important; }
          [data-testid="stFileUploader"] section button, [data-testid="stFileUploader"] section button * { color: #f8fafc !important; }
          [data-testid="stAlert"] p, [data-testid="stCaptionContainer"] p { color: #334155 !important; }
          [data-testid="stButton"] button { background: #fff !important; color: #172033 !important; border: 1px solid #64748b !important; }
          [data-testid="stButton"] button[kind="primary"] { background: #be123c !important; color: #fff !important; border-color: #9f1239 !important; }
          [data-testid="stMain"] [data-testid="stButton"] button[kind="primary"] p { color: #fff !important; }
          [data-testid="stButton"] button:disabled { background: #e2e8f0 !important; color: #64748b !important; border-color: #cbd5e1 !important; }
          [data-testid="stMain"] [data-testid="stMultiSelect"] [data-baseweb="tag"] {
            background: #dbeafe !important; border: 1px solid #2563eb !important;
          }
          [data-testid="stMain"] [data-testid="stMultiSelect"] [data-baseweb="tag"] * {
            color: #1e3a8a !important; -webkit-text-fill-color: #1e3a8a !important;
          }
          [data-testid="stSidebar"] [data-testid="stCheckbox"] label span { color: #f8fafc !important; }
          @media (max-width: 1200px) {
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
              flex-wrap: wrap;
            }
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
              flex: 1 1 100% !important;
              min-width: 0 !important;
              width: 100% !important;
            }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def discover_tasks() -> dict[str, dict[str, Any]]:
    tasks: dict[str, dict[str, Any]] = {}
    for path in sorted((APP_DIR / "tasks").glob("*.json")):
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(spec, dict) and spec.get("id"):
            spec["_path"] = str(path)
            tasks[str(spec["id"])] = spec
    return tasks


def normalize_task(raw: dict[str, Any]) -> dict[str, Any]:
    spec = dict(raw)
    spec["id"] = str(spec.get("id") or "uploaded_task")
    spec["name"] = str(spec.get("name") or spec["id"])
    prompt_path = spec.get("prompt_path")
    if prompt_path:
        resolved_prompt_path = resolve_workspace_path(str(prompt_path))
        if not resolved_prompt_path.exists():
            raise ValueError(f"Prompt file does not exist: {resolved_prompt_path}")
        spec["default_prompt"] = resolved_prompt_path.read_text(encoding="utf-8").strip()
        spec["_prompt_source"] = str(resolved_prompt_path)
    else:
        spec["default_prompt"] = str(spec.get("default_prompt") or "")
        spec["_prompt_source"] = "task JSON"
    spec["target_columns"] = [str(column) for column in spec.get("target_columns", [])]
    spec["hidden_columns"] = [str(column) for column in spec.get("hidden_columns", spec["target_columns"])]
    spec["scoring_columns"] = [str(column) for column in spec.get("scoring_columns", spec["target_columns"])]
    spec["id_columns"] = [str(column) for column in spec.get("id_columns", [])]
    spec["prediction_file"] = str(spec.get("prediction_file") or "test_pred.csv")
    required = spec.get("required_artifacts") or spec.get("required_deliverables") or [spec["prediction_file"]]
    spec["required_artifacts"] = [str(filename) for filename in required]
    spec["append_execution_contract"] = bool(spec.get("append_execution_contract", True))
    spec["score_weights"] = spec.get("score_weights") or DEFAULT_SCORE_WEIGHTS.copy()
    spec["pass_threshold"] = float(spec.get("pass_threshold", 60))
    return spec


def resolve_workspace_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (WORKSPACE / path).resolve()


def load_data(
    spec: dict[str, Any],
    train_upload,
    evaluation_upload,
    truth_upload,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    if train_upload is not None:
        train = pd.read_csv(train_upload)
    elif spec.get("train_path"):
        train = pd.read_csv(resolve_workspace_path(str(spec["train_path"])))
    else:
        raise ValueError("Upload a training CSV or provide train_path in the task JSON.")

    if evaluation_upload is not None:
        evaluation = pd.read_csv(evaluation_upload)
    elif spec.get("test_path"):
        evaluation = pd.read_csv(resolve_workspace_path(str(spec["test_path"])))
    else:
        raise ValueError("Upload an evaluation-input CSV or provide test_path in the task JSON.")

    if truth_upload is not None:
        ground_truth = pd.read_csv(truth_upload)
    elif spec.get("ground_truth_path"):
        ground_truth = pd.read_csv(resolve_workspace_path(str(spec["ground_truth_path"])))
    else:
        ground_truth = None
    return train, evaluation, ground_truth


def validate_data(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    ground_truth: pd.DataFrame | None,
    target_columns: list[str],
    id_columns: list[str],
    scoring_columns: list[str],
) -> tuple[list[dict[str, str]], bool, bool]:
    missing_scoring_columns = (
        list(scoring_columns)
        if ground_truth is None
        else [column for column in scoring_columns if column not in ground_truth.columns]
    )
    missing_truth_ids = (
        list(id_columns)
        if ground_truth is None
        else [column for column in id_columns if column not in ground_truth.columns]
    )
    checks = [
        {"Check": "Training rows", "Status": str(len(train)) if len(train) else "Missing"},
        {"Check": "Agent evaluation rows", "Status": str(len(evaluation)) if len(evaluation) else "Missing"},
        {"Check": "Target columns", "Status": ", ".join(target_columns) if target_columns else "Missing"},
        {
            "Check": "Hidden scoring truth",
            "Status": (
                "Ready"
                if ground_truth is not None and not missing_scoring_columns and not missing_truth_ids
                else "Unavailable: upload truth with " + ", ".join(dict.fromkeys(id_columns + scoring_columns))
            ),
        },
        {"Check": "Identifier columns", "Status": ", ".join(id_columns) if id_columns else "Row order"},
    ]
    targets_available = bool(target_columns) and all(column in train.columns for column in target_columns)
    identifiers_available = all(column in train.columns and column in evaluation.columns for column in id_columns)
    agent_columns = list(evaluation.columns)
    checks.append({"Check": "Agent input columns", "Status": ", ".join(agent_columns) if agent_columns else "Missing"})
    execution_ready = bool(len(train) and len(evaluation) and targets_available and identifiers_available and agent_columns)
    scoring_ready = bool(
        execution_ready
        and ground_truth is not None
        and len(ground_truth)
        and scoring_columns
        and not missing_scoring_columns
        and not missing_truth_ids
    )
    return checks, execution_ready, scoring_ready


def build_execution_prompt(
    prompt: str,
    target_columns: list[str],
    id_columns: list[str],
    prediction_file: str,
    required_artifacts: list[str],
) -> str:
    output_columns = id_columns + [column for column in target_columns if column not in id_columns]
    identifier_note = ", ".join(id_columns) if id_columns else "preserve test_input.csv row order"
    contract = f"""

Execution contract:
- Work only in the current task directory.
- `train.csv` contains observed data. `test_input.csv` contains test inputs with target values removed.
- Write predictions to `{prediction_file}`.
- The prediction file must contain: {", ".join(output_columns)}.
- Match evaluation rows by: {identifier_note}.
- Required artifacts: {", ".join(required_artifacts)}.
""".strip()
    return f"{prompt.strip()}\n\n{contract}".strip()


def result_label(result: dict[str, Any]) -> str:
    run_dir = Path(result["run_dir"])
    return f"{run_dir.parent.name.title()} / {run_dir.name.replace('_', ' ').title()}"


def result_rows(results: list[dict[str, Any]]) -> pd.DataFrame:
    dimension_keys = list(
        dict.fromkeys(
            key
            for result in results
            for key in ((result.get("score") or {}).get("dimensions") or {})
        )
    )
    rows = []
    for result in results:
        score = result.get("score") or {}
        dimensions = score.get("dimensions") or {}
        row = {
            "Run": result_label(result),
            "Single-run score": score.get("overall_score"),
            "Passed": score.get("passed"),
            "Runtime (s)": result.get("log", {}).get("elapsed_sec"),
            "Exit code": result.get("log", {}).get("return_code"),
        }
        for key in dimension_keys:
            row[DIMENSION_LABELS.get(key, key.replace("_", " ").title())] = dimensions.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def render_results(results: list[dict[str, Any]]) -> None:
    if not results:
        st.info("No runs are available in this batch.")
        return

    scored = [result for result in results if result.get("score")]
    scores = [float(result["score"].get("overall_score") or 0) for result in scored]
    runtimes = [float(result.get("log", {}).get("elapsed_sec") or 0) for result in results]
    completed = sum(result.get("log", {}).get("return_code") == 0 for result in results)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Runs", len(results))
    m2.metric("Completed", f"{completed} / {len(results)}")
    m3.metric("Average single-run score", f"{sum(scores) / len(scores):.1f} / 100" if scores else "Pending truth")
    m4.metric("Total runtime", f"{sum(runtimes):.1f}s")

    if not scored:
        predictions_available = any((Path(result["run_dir"]) / "test_pred.csv").exists() for result in results)
        if predictions_available:
            st.info("Prediction files are available. Scores require a hidden ground-truth evaluation CSV.")
        else:
            st.warning(
                "No prediction file was produced in this batch. Inspect the run log for the execution error; "
                "automatic scoring also requires a hidden ground-truth evaluation CSV."
            )

    table = result_rows(results)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(format="%.1f")
            for column in table.columns
            if column not in {"Run", "Passed", "Exit code"}
        },
    )
    if scored:
        score_scopes = {result["score"].get("score_scope") for result in scored}
        if "single_run_objective" in score_scopes:
            st.info(
                "This is a single-run objective diagnostic, not the published PhysArena composite score. "
                "The published score additionally requires cost normalization, repeat consistency and AI-judge "
                "scoring across the complete run matrix."
            )
        else:
            st.info("Scores on this page are per-run task diagnostics and are not published leaderboard aggregates.")
        figure = go.Figure()
        for index, result in enumerate(scored):
            dimensions = result["score"].get("dimensions") or {}
            available = [(key, value) for key, value in dimensions.items() if value is not None]
            if not available:
                continue
            labels = [DIMENSION_LABELS.get(key, key.replace("_", " ").title()) for key, _ in available]
            values = [float(value) for _, value in available]
            figure.add_trace(
                go.Scatterpolar(
                    r=values + values[:1],
                    theta=labels + labels[:1],
                    fill="toself",
                    name=result_label(result),
                    opacity=0.58,
                )
            )
        figure.update_layout(
            height=470,
            paper_bgcolor="#ffffff",
            font={"color": "#172033"},
            polar={
                "bgcolor": "#ffffff",
                "radialaxis": {"range": [0, 100], "gridcolor": "#cbd5e1", "tickfont": {"color": "#334155"}},
                "angularaxis": {"gridcolor": "#cbd5e1", "tickfont": {"color": "#172033"}},
            },
            legend={"font": {"color": "#172033"}},
            margin={"l": 55, "r": 55, "t": 35, "b": 35},
        )
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True})

    labels = [result_label(result) for result in results]
    selected_label = st.selectbox("Inspect run", labels, key="inspect_run")
    selected = results[labels.index(selected_label)]
    run_dir = Path(selected["run_dir"])
    score = selected.get("score") or {}
    left, right = st.columns(2)

    with left:
        st.markdown("#### Prediction output")
        prediction_file = score.get("prediction_file", "test_pred.csv")
        prediction_path = run_dir / prediction_file
        if prediction_path.exists():
            try:
                prediction = pd.read_csv(prediction_path)
                st.dataframe(prediction.head(100), hide_index=True, width="stretch", height=300)
                st.download_button("Download prediction CSV", prediction_path.read_bytes(), file_name=prediction_file, mime="text/csv")
            except Exception as exc:
                st.error(f"Could not read prediction output: {exc}")
        else:
            st.warning(score.get("prediction_error") or f"{prediction_file} was not produced.")

    with right:
        st.markdown("#### Score details")
        if not score:
            st.info("Automatic scoring is waiting for the hidden evaluation truth CSV.")
        elif score.get("published_score_compatible") is False:
            st.caption("Score scope: single-run diagnostic; not directly comparable with the published leaderboard.")
        metrics = score.get("target_metrics") or {}
        if metrics:
            metric_rows = [
                {
                    "Target": target,
                    "Metric": metric.get("metric"),
                    "Value": metric.get("value"),
                    "Score": metric.get("score"),
                    "Matched rows": metric.get("matched_rows"),
                }
                for target, metric in metrics.items()
            ]
            st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch", height=180)
        artifact_rows = [
            {"Artifact": name, "Present": present}
            for name, present in (score.get("artifact_checks") or {}).items()
        ]
        if artifact_rows:
            st.dataframe(pd.DataFrame(artifact_rows), hide_index=True, width="stretch")
        summary = selected.get("summary") or {}
        if summary:
            with st.expander("Model summary", expanded=False):
                st.json(summary)
        with st.expander("Run log", expanded=False):
            log = selected.get("log") or {}
            error = log.get("error") or log.get("stderr")
            if error:
                st.error(error)
            st.code((log.get("stdout") or "No stdout captured")[-12000:], language="text")


apply_styles()
require_developer_access()
tasks = discover_tasks()
statuses = agent_status()
if not tasks:
    st.error("Add a task JSON to PhysAgentBench/tasks before starting the app.")
    st.stop()

with st.sidebar:
    st.link_button("Public results", PUBLIC_RESULTS_URL, width="stretch")
    if st.button("Sign out", width="stretch"):
        st.session_state.pop("developer_authenticated", None)
        st.rerun()
    st.divider()
    st.markdown("### Run setup")
    manifest_upload = st.file_uploader("Task manifest (JSON)", type="json", key="task_manifest")
    uploaded_task_id = None
    if manifest_upload is not None:
        try:
            uploaded_task = json.loads(manifest_upload.getvalue().decode("utf-8"))
            if not isinstance(uploaded_task, dict) or not uploaded_task.get("id"):
                raise ValueError("The task manifest must be a JSON object with a non-empty id.")
            uploaded_task_id = str(uploaded_task["id"])
            uploaded_task["_path"] = f"uploaded:{manifest_upload.name}"
            tasks[uploaded_task_id] = uploaded_task
            st.success(f"Loaded task: {uploaded_task.get('name') or uploaded_task_id}")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid task manifest: {exc}")
    task_ids = list(tasks)
    default_task_index = task_ids.index(uploaded_task_id) if uploaded_task_id in task_ids else 0
    template_id = st.selectbox(
        "Task template",
        task_ids,
        format_func=lambda key: tasks[key].get("name") or key,
        index=default_task_index,
    )
    ready_agents = [agent for agent, status in statuses.items() if status["ready"]]
    st.markdown("**Agents**")
    agents = []
    for index, agent_name in enumerate(ready_agents):
        selected = st.checkbox(
            f"{agent_name.title()} (ready)",
            value=index == 0,
            key=f"agent_enabled_{agent_name}",
        )
        if selected:
            agents.append(agent_name)
            st.caption(f"Execution mode: {statuses[agent_name]['execution_mode']}")
    unavailable = [name for name, status in statuses.items() if not status["ready"]]
    if unavailable:
        with st.expander(f"Unavailable agents ({len(unavailable)})", expanded=False):
            for agent_name in unavailable:
                status = statuses[agent_name]
                reason = "CLI not installed" if not status["installed"] else f"Missing {status['required_key']}"
                st.caption(f"{agent_name.title()}: {reason}")
    with st.expander("Run options", expanded=False):
        run_count = st.number_input("Repeats per agent", min_value=1, max_value=5, value=1, step=1)
        timeout_seconds = st.number_input("Timeout per run (seconds)", min_value=60, max_value=3600, value=600, step=60)
        model = st.text_input("Model override", placeholder="Use agent default")
        needs_confirmation = any(not statuses[agent]["sandboxed"] for agent in agents)
        allow_unsafe = (
            st.checkbox(
                "I understand selected Agents may run without a sandbox",
                help="Qwen, Claude, Kimi and CodeBuddy use their unrestricted or auto-approval CLI modes. Runtime permissions differ by Agent.",
            )
            if needs_confirmation
            else True
        )
    if not ready_agents:
        st.error("No agent CLI is ready on this machine.")

template = tasks[template_id]
try:
    spec = normalize_task(template)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
st.markdown('<div class="product">PhysArena Developer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Configure a task, select agents, run isolated trials, and compare outputs and scores.</div>', unsafe_allow_html=True)

task_left, data_right = st.columns([1, 1.08], gap="large")
with task_left:
    with st.container(border=True):
        st.subheader("Task prompt")
        st.caption(f"Preset: {spec['name']}")
        prompt_upload = st.file_uploader("Prompt file (optional)", type=["txt", "md"])
        prompt_seed = spec["default_prompt"]
        if prompt_upload is not None:
            try:
                prompt_seed = prompt_upload.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                st.error("Prompt file must be UTF-8 text.")
                st.stop()
        prompt_source = prompt_upload.name if prompt_upload is not None else Path(spec["_prompt_source"]).name
        st.caption(f"Prompt source: {prompt_source}")
        prompt_key = f"prompt_{spec['id']}_{prompt_upload.name if prompt_upload else 'default'}"
        prompt = st.text_area("Prompt", value=prompt_seed, height=360, key=prompt_key)
        st.caption(f"{len(prompt.split())} words")

with data_right:
    with st.container(border=True):
        st.subheader("Task data")
        upload_train, upload_evaluation, upload_truth = st.columns(3)
        with upload_train:
            train_upload = st.file_uploader("Training data (CSV)", type="csv")
        with upload_evaluation:
            evaluation_upload = st.file_uploader("Agent evaluation input (CSV)", type="csv")
        with upload_truth:
            truth_upload = st.file_uploader(
                "Hidden scoring truth (CSV)",
                type="csv",
                help="Used only by the scorer. It is never copied into an Agent run directory.",
            )
        try:
            train_df, evaluation_df, ground_truth_df = load_data(
                spec, train_upload, evaluation_upload, truth_upload
            )
        except Exception as exc:
            st.error(f"Could not load data: {exc}")
            st.stop()

        hidden_in_evaluation = [column for column in spec["hidden_columns"] if column in evaluation_df.columns]
        agent_input_df = evaluation_df.drop(columns=hidden_in_evaluation)
        shared_columns = [column for column in agent_input_df.columns if column in train_df.columns]
        target_options = list(dict.fromkeys(
            [column for column in spec["target_columns"] if column in train_df.columns]
            + [column for column in train_df.columns if column not in agent_input_df.columns]
        ))
        default_targets = [column for column in spec["target_columns"] if column in target_options]
        target_columns = st.multiselect("Target columns", target_options, default=default_targets)
        identifier_options = [column for column in shared_columns if column not in target_columns]
        default_identifiers = [column for column in spec["id_columns"] if column in identifier_options]
        id_columns = st.multiselect("Identifier columns (optional)", identifier_options, default=default_identifiers)
        checks, data_ready, scoring_ready = validate_data(
            train_df,
            agent_input_df,
            ground_truth_df,
            target_columns,
            id_columns,
            spec["scoring_columns"],
        )
        view = st.radio(
            "Preview",
            ["Training data", "Agent evaluation input", "Hidden truth schema"],
            horizontal=True,
        )
        if view == "Training data":
            preview = train_df.head(20)
        elif view == "Agent evaluation input":
            preview = agent_input_df.head(20)
        elif ground_truth_df is not None:
            preview = pd.DataFrame(
                {"Column": ground_truth_df.columns, "Data type": ground_truth_df.dtypes.astype(str).values}
            )
        else:
            preview = pd.DataFrame(columns=["Column", "Data type"])
        if hidden_in_evaluation:
            st.warning(
                "Columns declared hidden in the task manifest were removed from the Agent input: "
                + ", ".join(hidden_in_evaluation)
            )
        if view == "Hidden truth schema":
            st.info("Only the schema is shown. Hidden truth values remain private and are passed only to the scorer.")
        a, b, c = st.columns(3)
        a.metric("Training rows", f"{len(train_df):,}")
        b.metric("Agent evaluation rows", f"{len(agent_input_df):,}")
        c.metric("Agent input columns", len(agent_input_df.columns))
        st.dataframe(preview, hide_index=True, width="stretch", height=220)
        if scoring_ready:
            st.success("Agent execution and automatic scoring are ready.")
        elif data_ready:
            st.warning(
                "Agent execution is ready. Automatic scoring requires a separate hidden truth CSV with: "
                + ", ".join(dict.fromkeys(id_columns + spec["scoring_columns"]))
            )
        else:
            st.error("The uploaded data does not yet satisfy the task execution contract.")
        with st.expander("Input contract", expanded=False):
            st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")

runtime_spec = {
    **spec,
    "target_columns": target_columns,
    "id_columns": id_columns,
    "scoring_columns": spec["scoring_columns"],
}
unavailable_agents = [agent for agent in agents if not statuses[agent]["ready"]]
cannot_run = not agents or bool(unavailable_agents) or not prompt.strip() or not data_ready or not allow_unsafe
if unavailable_agents:
    st.warning("Unavailable agents: " + ", ".join(agent.title() for agent in unavailable_agents))
if not data_ready:
    st.error("Select target columns present in the training CSV and keep compatible identifier and evaluation-input columns.")

run_clicked = st.button("Run benchmark", type="primary", width="stretch", disabled=cannot_run)
if run_clicked:
    batch_dir = new_batch_dir(runtime_spec["id"])
    execution_prompt = (
        build_execution_prompt(
            prompt,
            target_columns,
            id_columns,
            runtime_spec["prediction_file"],
            runtime_spec["required_artifacts"],
        )
        if runtime_spec["append_execution_contract"]
        else prompt.strip()
    )
    save_batch_metadata(
        batch_dir,
        {
            "task": runtime_spec,
            "agents": agents,
            "model": model or None,
            "run_count": int(run_count),
            "timeout_seconds": int(timeout_seconds),
            "created": datetime.now().isoformat(),
            "prompt": prompt,
            "score_scope": (
                "single_run_objective"
                if runtime_spec.get("scorer") == "particle_identification_dedx"
                else "single_run_task"
            ),
            "published_score_compatible": False,
            "hidden_truth_supplied": scoring_ready,
        },
    )
    start_batch_job(
        batch_dir=batch_dir,
        agents=agents,
        run_count=int(run_count),
        train_df=train_df,
        evaluation_df=agent_input_df,
        ground_truth_df=ground_truth_df if scoring_ready else None,
        prompt=execution_prompt,
        timeout_seconds=int(timeout_seconds),
        model=model or None,
        task_spec=runtime_spec,
    )
    st.session_state["selected_batch"] = str(batch_dir)
    st.success("Benchmark queued in the background. You can refresh this page without interrupting the batch.")

st.divider()
st.subheader("Results")
batches = list_batches()
if batches:
    selected_default = 0
    if st.session_state.get("selected_batch") in [str(path) for path in batches]:
        selected_default = [str(path) for path in batches].index(st.session_state["selected_batch"])
    selected_batch_value = st.selectbox(
        "Run history",
        [str(path) for path in batches],
        format_func=lambda value: Path(value).name,
        index=selected_default,
    )
    selected_batch_path = Path(selected_batch_value)
    job = get_job_status(selected_batch_path)
    if job:
        state = job.get("state", "unknown")
        completed_runs = int(job.get("completed") or 0)
        total_runs = int(job.get("total") or 0)
        if state in {"queued", "running"}:
            st.info(f"Batch {state}: {job.get('current', '')} ({completed_runs}/{total_runs})")
            st.progress(completed_runs / max(total_runs, 1))
            st.caption(
                "Refreshing or reconnecting the browser does not stop this batch. A full Streamlit server restart "
                "does interrupt in-memory jobs."
            )
            st.button("Refresh batch status", key=f"refresh_{selected_batch_path.name}")
        elif state == "failed":
            st.error(f"Batch failed after {completed_runs}/{total_runs} runs: {job.get('error', 'Unknown error')}")
        elif state == "completed":
            st.success(f"Batch completed: {completed_runs}/{total_runs} runs")
    _, batch_results = load_batch(selected_batch_path)
    render_results(batch_results)
else:
    st.info("Run the benchmark to create the first result batch.")
