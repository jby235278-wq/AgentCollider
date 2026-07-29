from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
WORKSPACE = APP_DIR.parent
sys.path.insert(0, str(WORKSPACE))

from PhysAgentBench.runner import (  # noqa: E402
    DEFAULT_SCORE_WEIGHTS,
    agent_status,
    list_batches,
    load_batch,
    new_batch_dir,
    prepare_run,
    run_agent,
    save_batch_metadata,
    score_run,
)


DIMENSION_LABELS = {
    "classification_score": "Classification quality",
    "dedx_score": "dE/dx estimation",
    "physics_score": "Physics plausibility",
    "self_assessment_score": "Self-assessment calibration",
}


st.set_page_config(page_title="Agent Benchmark Developer", page_icon="AB", layout="wide", initial_sidebar_state="expanded")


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


def load_data(spec: dict[str, Any], train_upload, test_upload) -> tuple[pd.DataFrame, pd.DataFrame]:
    if train_upload is not None:
        train = pd.read_csv(train_upload)
    elif spec.get("train_path"):
        train = pd.read_csv(resolve_workspace_path(str(spec["train_path"])))
    else:
        raise ValueError("Upload a training CSV or provide train_path in the task JSON.")

    if test_upload is not None:
        test = pd.read_csv(test_upload)
    elif spec.get("test_path"):
        test = pd.read_csv(resolve_workspace_path(str(spec["test_path"])))
    else:
        raise ValueError("Upload an evaluation-input CSV or provide test_path in the task JSON.")
    return train, test


def validate_data(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_columns: list[str],
    id_columns: list[str],
    expected_hidden_columns: list[str],
) -> tuple[list[dict[str, str]], bool, bool]:
    hidden_columns = [column for column in expected_hidden_columns if column in test.columns]
    missing_hidden_columns = [column for column in expected_hidden_columns if column not in test.columns]
    checks = [
        {"Check": "Training rows", "Status": str(len(train)) if len(train) else "Missing"},
        {"Check": "Evaluation rows", "Status": str(len(test)) if len(test) else "Missing"},
        {"Check": "Target columns", "Status": ", ".join(target_columns) if target_columns else "Missing"},
        {
            "Check": "Automatic scoring",
            "Status": "Ready" if not missing_hidden_columns else "Unavailable: missing " + ", ".join(missing_hidden_columns),
        },
        {"Check": "Identifier columns", "Status": ", ".join(id_columns) if id_columns else "Row order"},
    ]
    targets_available = bool(target_columns) and all(column in train.columns for column in target_columns)
    identifiers_available = all(column in train.columns and column in test.columns for column in id_columns)
    agent_columns = [column for column in test.columns if column not in hidden_columns]
    checks.append({"Check": "Agent input columns", "Status": ", ".join(agent_columns) if agent_columns else "Missing"})
    execution_ready = bool(len(train) and len(test) and targets_available and identifiers_available and agent_columns)
    scoring_ready = execution_ready and bool(expected_hidden_columns) and not missing_hidden_columns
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
    rows = []
    for result in results:
        score = result.get("score") or {}
        dimensions = score.get("dimensions") or {}
        row = {
            "Run": result_label(result),
            "Overall": score.get("overall_score"),
            "Passed": score.get("passed"),
            "Runtime (s)": result.get("log", {}).get("elapsed_sec"),
            "Exit code": result.get("log", {}).get("return_code"),
        }
        for key, label in DIMENSION_LABELS.items():
            row[label] = dimensions.get(key)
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
    m3.metric("Average score", f"{sum(scores) / len(scores):.1f} / 100" if scores else "Pending truth")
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
tasks = discover_tasks()
statuses = agent_status()
if not tasks:
    st.error("Add a task JSON to PhysAgentBench/tasks before starting the app.")
    st.stop()

with st.sidebar:
    st.markdown("### Run setup")
    template_id = st.selectbox("Task template", list(tasks), format_func=lambda key: tasks[key]["name"])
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
        allow_unsafe = st.checkbox("Allow unrestricted CLI tools") if needs_confirmation else True
    if not ready_agents:
        st.error("No agent CLI is ready on this machine.")

template = tasks[template_id]
try:
    spec = normalize_task(template)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
st.markdown('<div class="product">Agent Benchmark Developer</div>', unsafe_allow_html=True)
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
        upload_left, upload_right = st.columns(2)
        with upload_left:
            train_upload = st.file_uploader("Training data (CSV)", type="csv")
        with upload_right:
            test_upload = st.file_uploader("Evaluation input or hidden truth (CSV)", type="csv")
        try:
            train_df, test_df = load_data(spec, train_upload, test_upload)
        except Exception as exc:
            st.error(f"Could not load data: {exc}")
            st.stop()

        shared_columns = [column for column in test_df.columns if column in train_df.columns]
        target_options = list(dict.fromkeys(
            [column for column in spec["target_columns"] if column in train_df.columns]
            + [column for column in train_df.columns if column not in test_df.columns]
        ))
        default_targets = [column for column in spec["target_columns"] if column in target_options]
        target_columns = st.multiselect("Target columns", target_options, default=default_targets)
        identifier_options = [column for column in shared_columns if column not in target_columns]
        default_identifiers = [column for column in spec["id_columns"] if column in identifier_options]
        id_columns = st.multiselect("Identifier columns (optional)", identifier_options, default=default_identifiers)
        hidden_columns = [column for column in spec["hidden_columns"] if column in test_df.columns]
        checks, data_ready, scoring_ready = validate_data(
            train_df, test_df, target_columns, id_columns, spec["hidden_columns"]
        )
        test_input_df = test_df.drop(columns=hidden_columns)
        view = st.radio("Preview", ["Training data", "Agent test input"], horizontal=True)
        preview = train_df if view == "Training data" else test_input_df
        if view == "Agent test input":
            st.info("Any hidden truth columns are removed before data is copied into the agent run directory.")
        a, b, c = st.columns(3)
        a.metric("Training rows", f"{len(train_df):,}")
        b.metric("Evaluation rows", f"{len(test_df):,}")
        c.metric("Agent input columns", len(test_input_df.columns))
        st.dataframe(preview.head(20), hide_index=True, width="stretch", height=220)
        if scoring_ready:
            st.success("Agent execution and automatic scoring are ready.")
        else:
            st.warning("Agent execution is ready. Automatic scoring will remain unavailable until hidden truth is supplied.")
        with st.expander("Input contract", expanded=False):
            st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")

runtime_spec = {
    **spec,
    "target_columns": target_columns,
    "id_columns": id_columns,
    "hidden_columns": hidden_columns,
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
        },
    )
    with st.status("Running benchmark", expanded=True) as status_box:
        for agent in agents:
            for run_number in range(1, int(run_count) + 1):
                st.write(f"{agent.title()} run {run_number}/{run_count}: preparing workspace")
                run_dir = prepare_run(batch_dir, agent, run_number, train_df, test_df, hidden_columns, execution_prompt)
                log = run_agent(agent, execution_prompt, run_dir, int(timeout_seconds), model or None)
                if scoring_ready:
                    score_run(run_dir, test_df, runtime_spec)
        status_box.update(label="Benchmark completed", state="complete", expanded=False)
    st.session_state["selected_batch"] = str(batch_dir)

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
    _, batch_results = load_batch(Path(selected_batch_value))
    render_results(batch_results)
else:
    st.info("Run the benchmark to create the first result batch.")
