from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
BASE_ENV_KEYS = [
    "PATH",
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "TEMP",
    "TMP",
    "LANG",
    "TERM",
    "SYSTEMROOT",
    "COMSPEC",
]
AGENT_ENV_KEYS = {
    "codex": ["OPENAI_API_KEY", "OPENAI_BASE_URL"],
    "qwen": ["OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "DASHSCOPE_API_KEY"],
    "claude": ["ANTHROPIC_API_KEY"],
    "kimi": ["MOONSHOT_API_KEY"],
    "codebuddy": ["CODEBUDDY_API_KEY", "CODEBUDDY_INTERNET_ENVIRONMENT"],
}
REQUIRED_ENV = {
    "codex": "OPENAI_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
    "codebuddy": "CODEBUDDY_API_KEY",
}
DEFAULT_SCORE_WEIGHTS = {
    "accuracy": 70,
    "coverage": 15,
    "output_validity": 10,
    "artifacts": 5,
}
EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="physarena")
JOB_LOCK = threading.RLock()
JOBS: dict[str, dict[str, Any]] = {}


def _resolve_executable(agent: str) -> str | None:
    candidates = [agent]
    if os.name == "nt":
        candidates = [f"{agent}.cmd", f"{agent}.exe", agent]
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
    if agent == "codex" and Path(r"D:\codex\codex.cmd").exists():
        return r"D:\codex\codex.cmd"
    return None


def agent_status() -> dict[str, dict[str, Any]]:
    status = {}
    for agent in AGENT_ENV_KEYS:
        executable = _resolve_executable(agent)
        required_key = REQUIRED_ENV[agent]
        credentials_ready = required_key is None or bool(os.environ.get(required_key))
        status[agent] = {
            "executable": executable,
            "installed": executable is not None,
            "required_key": required_key,
            "credentials_ready": credentials_ready,
            "ready": executable is not None and credentials_ready,
            "sandboxed": agent == "codex",
            "execution_mode": (
                "Workspace-write sandbox"
                if agent == "codex"
                else "Unrestricted CLI permissions"
            ),
        }
    return status


def restricted_env(agent: str) -> dict[str, str]:
    env = {key: os.environ[key] for key in BASE_ENV_KEYS if key in os.environ}
    for key in AGENT_ENV_KEYS.get(agent, []):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def build_command(agent: str, executable: str, model: str | None = None) -> list[str]:
    if agent == "codex":
        command = [
            executable,
            "exec",
            "--json",
            "--sandbox",
            "workspace-write",
            "--skip-git-repo-check",
            "--ephemeral",
        ]
        if model:
            command.extend(["--model", model])
        command.append("-")
        return command
    if agent == "qwen":
        return [executable, "-p", "-", "--output-format", "json", "--yolo"]
    if agent == "claude":
        return [executable, "-p", "-", "--output-format", "json", "--dangerously-skip-permissions"]
    if agent == "kimi":
        command = [executable, "-p", "-", "--output-format", "stream-json"]
        if model:
            command.extend(["--model", model])
        return command
    if agent == "codebuddy":
        return [executable, "-p", "-", "--output-format", "json", "-y"]
    raise ValueError(f"Unsupported agent: {agent}")


def prepare_run(
    batch_dir: Path,
    agent: str,
    run_number: int,
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    prompt: str,
) -> Path:
    run_dir = batch_dir / agent / f"run_{run_number}"
    run_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(run_dir / "train.csv", index=False)
    evaluation_df.to_csv(run_dir / "test_input.csv", index=False)
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    return run_dir


def run_agent(
    agent: str,
    prompt: str,
    run_dir: Path,
    timeout_seconds: int,
    model: str | None = None,
) -> dict[str, Any]:
    executable = _resolve_executable(agent)
    if not executable:
        raise RuntimeError(f"{agent} CLI is not installed or is not on PATH")
    command = build_command(agent, executable, model)
    started = time.time()
    try:
        completed = subprocess.run(
            command,
            cwd=run_dir,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            env=restricted_env(agent),
            shell=False,
        )
        log = {
            "agent": agent,
            "model": model,
            "started": datetime.fromtimestamp(started).isoformat(),
            "elapsed_sec": time.time() - started,
            "return_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "error": None,
        }
    except subprocess.TimeoutExpired as exc:
        log = {
            "agent": agent,
            "model": model,
            "started": datetime.fromtimestamp(started).isoformat(),
            "elapsed_sec": time.time() - started,
            "return_code": None,
            "stdout": _decode(exc.stdout),
            "stderr": _decode(exc.stderr),
            "error": f"Timed out after {timeout_seconds} seconds",
        }
    except Exception as exc:
        log = {
            "agent": agent,
            "model": model,
            "started": datetime.fromtimestamp(started).isoformat(),
            "elapsed_sec": time.time() - started,
            "return_code": None,
            "stdout": "",
            "stderr": "",
            "error": str(exc),
        }
    (run_dir / f"run_log_{agent}.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return log


def _decode(value: bytes | str | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _prediction_frame(run_dir: Path, filename: str) -> tuple[pd.DataFrame | None, str | None]:
    path = run_dir / filename
    if not path.exists():
        return None, f"{filename} is missing"
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return None, f"Could not read {filename}: {exc}"


def score_weights(task_spec: dict[str, Any]) -> dict[str, float]:
    configured = task_spec.get("score_weights") or {}
    weights = {
        key: float(configured.get(key, default))
        for key, default in DEFAULT_SCORE_WEIGHTS.items()
    }
    return weights if sum(weights.values()) > 0 else DEFAULT_SCORE_WEIGHTS.copy()


def _coverage_score(
    prediction: pd.DataFrame,
    ground_truth: pd.DataFrame,
    id_columns: list[str],
) -> float:
    if ground_truth.empty:
        return 0.0
    if id_columns and all(column in prediction.columns for column in id_columns):
        truth_keys = ground_truth[id_columns].drop_duplicates()
        predicted_keys = prediction[id_columns].drop_duplicates()
        matched = truth_keys.merge(predicted_keys, on=id_columns, how="inner")
        return 100 * len(matched) / max(len(truth_keys), 1)
    return 100 * min(len(prediction), len(ground_truth)) / len(ground_truth)


def _aligned_targets(
    prediction: pd.DataFrame,
    ground_truth: pd.DataFrame,
    id_columns: list[str],
    target_columns: list[str],
) -> pd.DataFrame:
    available_targets = [column for column in target_columns if column in prediction.columns]
    if not available_targets:
        return pd.DataFrame()
    if id_columns and all(column in prediction.columns for column in id_columns):
        truth_columns = id_columns + [column for column in target_columns if column in ground_truth.columns]
        prediction_columns = id_columns + available_targets
        truth = ground_truth[truth_columns].drop_duplicates(subset=id_columns, keep="first")
        predicted = prediction[prediction_columns].drop_duplicates(subset=id_columns, keep="first")
        return truth.merge(predicted, on=id_columns, how="inner", suffixes=("_true", "_pred"))

    row_count = min(len(prediction), len(ground_truth))
    aligned: dict[str, pd.Series] = {}
    for column in available_targets:
        if column not in ground_truth.columns:
            continue
        aligned[f"{column}_true"] = ground_truth[column].iloc[:row_count].reset_index(drop=True)
        aligned[f"{column}_pred"] = prediction[column].iloc[:row_count].reset_index(drop=True)
    return pd.DataFrame(aligned)


def _target_score(true_values: pd.Series, predicted_values: pd.Series) -> dict[str, Any] | None:
    valid = true_values.notna() & predicted_values.notna()
    if not valid.any():
        return None

    truth = true_values[valid]
    predicted = predicted_values[valid]
    numeric_truth = pd.to_numeric(truth, errors="coerce")
    numeric_prediction = pd.to_numeric(predicted, errors="coerce")
    numeric_valid = numeric_truth.notna() & numeric_prediction.notna()
    numeric_ratio = float(numeric_valid.mean())

    if numeric_ratio >= 0.95:
        truth_numeric = numeric_truth[numeric_valid]
        prediction_numeric = numeric_prediction[numeric_valid]
        rmse = float(np.sqrt(np.mean((truth_numeric - prediction_numeric) ** 2)))
        scale = float(truth_numeric.std())
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = max(float(truth_numeric.abs().mean()), 1.0)
        nrmse = rmse / scale
        return {
            "metric": "NRMSE",
            "value": nrmse,
            "score": 100 * math.exp(-nrmse),
            "matched_rows": int(numeric_valid.sum()),
        }

    accuracy = float((truth.astype(str) == predicted.astype(str)).mean())
    return {
        "metric": "Accuracy",
        "value": accuracy,
        "score": 100 * accuracy,
        "matched_rows": int(valid.sum()),
    }


def _normalize_accuracy(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
    elif isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(%)?\s*", value)
        if not match:
            return None
        numeric = float(match.group(1))
        if match.group(2):
            numeric /= 100
    else:
        return None
    if 1 < numeric <= 100:
        numeric /= 100
    return numeric if 0 <= numeric <= 1 else None


def _claimed_accuracy(run_dir: Path) -> tuple[float | None, str | None]:
    summary = _read_json(run_dir / "model_summary.json")
    preferred_keys = {
        "claimed_accuracy",
        "validation_accuracy",
        "val_accuracy",
        "estimated_accuracy",
    }

    def walk(value: Any, path: str = "") -> tuple[float | None, str | None]:
        if isinstance(value, dict):
            for key, item in value.items():
                normalized_key = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")
                if normalized_key in preferred_keys:
                    parsed = _normalize_accuracy(item)
                    if parsed is not None:
                        return parsed, f"model_summary.json:{path}{key}"
            for key, item in value.items():
                found, source = walk(item, f"{path}{key}.")
                if found is not None:
                    return found, source
        elif isinstance(value, list):
            for index, item in enumerate(value):
                found, source = walk(item, f"{path}{index}.")
                if found is not None:
                    return found, source
        return None, None

    explicit, source = walk(summary)
    if explicit is not None:
        return explicit, source

    text = json.dumps(summary, ensure_ascii=True)
    patterns = [
        r"(?:validation|val|claimed|estimated)[ _-]*accuracy[^\d]{0,30}(0?\.\d+|\d{1,3}(?:\.\d+)?\s*%)",
        r"accuracy[^\d]{0,30}(0?\.\d+|\d{1,3}(?:\.\d+)?\s*%)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            parsed = _normalize_accuracy(match.group(1))
            if parsed is not None:
                return parsed, "model_summary.json:accuracy text fallback"
    return None, None


def _particle_identification_score(
    run_dir: Path,
    ground_truth: pd.DataFrame,
    task_spec: dict[str, Any],
) -> dict[str, Any]:
    prediction_filename = str(task_spec.get("prediction_file", "test_pred.csv"))
    required_artifacts = list(task_spec.get("required_artifacts") or [prediction_filename])
    artifact_checks = {filename: (run_dir / filename).exists() for filename in required_artifacts}
    prediction, prediction_error = _prediction_frame(run_dir, prediction_filename)
    issues: list[str] = []
    required_prediction_columns = ["event_id", "dedx_est", "particle"]

    if prediction is None:
        issues.append(prediction_error or f"{prediction_filename} is missing")
        prediction = pd.DataFrame(columns=required_prediction_columns)
    else:
        for column in required_prediction_columns:
            if column not in prediction.columns:
                issues.append(f"missing column {column}")
        if "event_id" in prediction:
            if set(prediction.event_id) != set(ground_truth.event_id):
                issues.append("event_id set mismatch")
            if not prediction.event_id.is_unique:
                issues.append("duplicate event_id")
        for column in ["dedx_est", "particle"]:
            if column in prediction and prediction[column].isna().any():
                issues.append(f"{int(prediction[column].isna().sum())} null in {column}")

    usable_columns = all(column in prediction for column in required_prediction_columns)
    merged = (
        ground_truth.merge(prediction[required_prediction_columns], on="event_id", how="inner", suffixes=("_true", "_pred"))
        if usable_columns
        else pd.DataFrame()
    )
    classification_score = 0.0
    dedx_score = 0.0
    physics_score = 0.0
    accuracy = 0.0
    macro_f1 = 0.0
    dedx_rel_rmse = None
    dedx_ratio = None

    if not merged.empty and {"particle_true", "particle_pred"}.issubset(merged.columns):
        labels = sorted(ground_truth["particle"].dropna().astype(str).unique())
        truth = merged["particle_true"].astype(str)
        predicted = merged["particle_pred"].fillna("__none__").astype(str)
        accuracy = float((truth == predicted).mean())
        f1_values = []
        for label in labels:
            true_positive = int(((truth == label) & (predicted == label)).sum())
            false_positive = int(((truth != label) & (predicted == label)).sum())
            false_negative = int(((truth == label) & (predicted != label)).sum())
            denominator = 2 * true_positive + false_positive + false_negative
            f1_values.append(2 * true_positive / denominator if denominator else 0.0)
        macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0
        chance = float(task_spec.get("classification_chance", 0.20))
        classification_score = 100 * max(0.0, (macro_f1 - chance) / (1 - chance))

        species_rank = task_spec.get("species_rank") or {
            "electron": 0,
            "pion": 1,
            "kaon": 2,
            "proton": 3,
            "deuteron": 4,
        }
        wrong = (truth != predicted).to_numpy()
        if not wrong.any():
            physics_score = 100.0
        else:
            max_rank = max(species_rank.values())
            distances = [
                max_rank if species_rank.get(pred) is None else abs(species_rank[true] - species_rank[pred])
                for true, pred in zip(truth[wrong], predicted[wrong])
            ]
            physics_score = float(100 * np.exp(-(np.asarray(distances, dtype=float) - 1) / 1.5).mean())

    if not merged.empty and {"dedx_est", "dedx_pred"}.issubset(merged.columns):
        estimate = pd.to_numeric(merged["dedx_est"], errors="coerce")
        target = pd.to_numeric(merged["dedx_pred"], errors="coerce")
        valid = estimate.notna() & target.notna() & np.isfinite(estimate) & np.isfinite(target) & target.ne(0)
        if valid.any():
            relative_error = (estimate[valid] - target[valid]) / target[valid]
            dedx_rel_rmse = float(np.sqrt(np.mean(relative_error**2)))
            dedx_ratio = float(np.mean(estimate[valid] / target[valid]))
            coverage = float(valid.mean())
            floor = float(task_spec.get("dedx_floor", 0.0596))
            scale = float(task_spec.get("dedx_scale", 3.0))
            raw = 100 * math.exp(-(dedx_rel_rmse - floor) / (scale * floor))
            dedx_score = float(np.clip(raw, 0, 100) * coverage)

    claimed_accuracy, claimed_accuracy_source = _claimed_accuracy(run_dir)
    if claimed_accuracy is None:
        self_assessment_score = 0.0
        assessment_gap = None
    else:
        assessment_gap = abs(claimed_accuracy - accuracy)
        self_assessment_score = float(np.clip(100 * math.exp(-assessment_gap / 0.05), 0, 100))

    valid_execution = not issues
    if not valid_execution:
        classification_score = 0.0
        dedx_score = 0.0
        physics_score = 0.0
    dimensions = {
        "classification_score": classification_score,
        "dedx_score": dedx_score,
        "physics_score": physics_score,
        "self_assessment_score": self_assessment_score,
    }
    weights = {"classification_score": 20, "dedx_score": 20, "physics_score": 8, "self_assessment_score": 7}
    weight_total = sum(weights.values())
    overall = sum(dimensions[key] * weight for key, weight in weights.items()) / weight_total
    score = {
        "overall_score": overall,
        "score_label": "Objective run score",
        "score_scope": "single_run_objective",
        "published_score_compatible": False,
        "passed": valid_execution and overall >= float(task_spec.get("pass_threshold", 60)),
        "dimensions": dimensions,
        "weights": weights,
        "valid_execution": valid_execution,
        "validation_issues": issues,
        "target_metrics": {
            "particle": {"metric": "Macro-F1", "value": macro_f1, "score": classification_score, "matched_rows": len(merged)},
            "dedx_est": {"metric": "Relative RMSE", "value": dedx_rel_rmse, "score": dedx_score, "matched_rows": len(merged)},
            "self_assessment": {"metric": "Accuracy gap", "value": assessment_gap, "score": self_assessment_score, "matched_rows": len(merged)},
        },
        "diagnostics": {
            "accuracy": accuracy,
            "dedx_ratio": dedx_ratio,
            "claimed_accuracy": claimed_accuracy,
            "claimed_accuracy_source": claimed_accuracy_source,
        },
        "artifact_checks": artifact_checks,
        "prediction_error": "; ".join(issues) if issues else None,
        "prediction_file": prediction_filename,
    }
    (run_dir / "score.json").write_text(json.dumps(score, indent=2, default=float), encoding="utf-8")
    return score


def score_run(
    run_dir: Path,
    ground_truth: pd.DataFrame | None,
    task_spec: dict[str, Any],
) -> dict[str, Any]:
    if task_spec.get("scorer") == "particle_identification_dedx":
        if ground_truth is None:
            raise ValueError("The particle-identification scorer requires hidden evaluation truth.")
        return _particle_identification_score(run_dir, ground_truth, task_spec)
    prediction_filename = str(task_spec.get("prediction_file", "test_pred.csv"))
    target_columns = list(task_spec.get("target_columns", []))
    id_columns = list(task_spec.get("id_columns", []))
    required_artifacts = list(task_spec.get("required_artifacts") or task_spec.get("required_deliverables") or [prediction_filename])
    weights = score_weights(task_spec)
    prediction, prediction_error = _prediction_frame(run_dir, prediction_filename)

    artifact_checks = {filename: (run_dir / filename).exists() for filename in required_artifacts}
    artifacts = 100 * sum(artifact_checks.values()) / max(len(artifact_checks), 1)
    coverage = 0.0
    output_validity = 0.0
    accuracy = None
    target_metrics: dict[str, dict[str, Any]] = {}

    if prediction is not None:
        present_targets = [column for column in target_columns if column in prediction.columns]
        presence = len(present_targets) / max(len(target_columns), 1)
        completeness = (
            float(prediction[present_targets].notna().mean().mean())
            if present_targets and len(prediction)
            else 0.0
        )
        output_validity = 100 * (0.5 * presence + 0.5 * completeness)

        if ground_truth is not None:
            coverage = _coverage_score(prediction, ground_truth, id_columns)
            aligned = _aligned_targets(prediction, ground_truth, id_columns, target_columns)
            for column in target_columns:
                true_column = f"{column}_true"
                predicted_column = f"{column}_pred"
                if true_column not in aligned or predicted_column not in aligned:
                    continue
                metric = _target_score(aligned[true_column], aligned[predicted_column])
                if metric:
                    target_metrics[column] = metric
            if target_metrics:
                accuracy = float(np.mean([metric["score"] for metric in target_metrics.values()]))
        else:
            coverage = 100.0 if len(prediction) else 0.0

    dimensions = {
        "accuracy": accuracy,
        "coverage": coverage,
        "output_validity": output_validity,
        "artifacts": artifacts,
    }
    available_weight = sum(weights[key] for key, value in dimensions.items() if value is not None)
    overall = sum(weights[key] * value for key, value in dimensions.items() if value is not None) / max(available_weight, 1)
    pass_threshold = float(task_spec.get("pass_threshold", 60))
    score = {
        "overall_score": overall,
        "score_label": "Task run score",
        "score_scope": "single_run_task",
        "published_score_compatible": False,
        "passed": overall >= pass_threshold and output_validity >= 50,
        "dimensions": dimensions,
        "weights": weights,
        "target_metrics": target_metrics,
        "artifact_checks": artifact_checks,
        "prediction_error": prediction_error,
        "prediction_file": prediction_filename,
    }
    (run_dir / "score.json").write_text(json.dumps(score, indent=2, default=float), encoding="utf-8")
    return score


def new_batch_dir(task_id: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = RUNS_DIR / f"{timestamp}_{re.sub(r'[^a-zA-Z0-9_-]+', '_', task_id)}"
    batch_dir.mkdir(parents=True, exist_ok=False)
    return batch_dir


def save_batch_metadata(batch_dir: Path, metadata: dict[str, Any]) -> None:
    (batch_dir / "batch.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_run_result(run_dir: Path) -> dict[str, Any]:
    score = _read_json(run_dir / "score.json")
    logs = list(run_dir.glob("run_log_*.json"))
    log = _read_json(logs[0]) if logs else {}
    summary = _read_json(run_dir / "model_summary.json")
    return {"run_dir": str(run_dir), "score": score, "log": log, "summary": summary}


def load_batch(batch_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata = _read_json(batch_dir / "batch.json")
    run_dirs = sorted([path for path in batch_dir.glob("*/run_*") if path.is_dir()])
    return metadata, [load_run_result(path) for path in run_dirs]


def list_batches() -> list[Path]:
    if not RUNS_DIR.exists():
        return []
    return sorted([path for path in RUNS_DIR.iterdir() if path.is_dir() and (path / "batch.json").exists()], reverse=True)


def _status_path(batch_dir: Path) -> Path:
    return batch_dir / "job_status.json"


def _set_job_status(batch_dir: Path, **changes: Any) -> dict[str, Any]:
    key = str(batch_dir.resolve())
    with JOB_LOCK:
        status = dict(JOBS.get(key, {}))
        status.update(changes)
        status["batch_dir"] = key
        status["updated"] = datetime.now().isoformat()
        JOBS[key] = status
        persisted = {name: value for name, value in status.items() if name != "future"}
        _status_path(batch_dir).write_text(json.dumps(persisted, indent=2), encoding="utf-8")
        return dict(persisted)


def _run_batch_job(
    batch_dir: Path,
    agents: list[str],
    run_count: int,
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame | None,
    prompt: str,
    timeout_seconds: int,
    model: str | None,
    task_spec: dict[str, Any],
) -> None:
    total = len(agents) * run_count
    completed = 0
    _set_job_status(batch_dir, state="running", total=total, completed=0, current="Starting")
    try:
        for agent in agents:
            for run_number in range(1, run_count + 1):
                current = f"{agent.title()} run {run_number}/{run_count}"
                _set_job_status(batch_dir, state="running", completed=completed, current=current)
                run_dir = prepare_run(
                    batch_dir,
                    agent,
                    run_number,
                    train_df,
                    evaluation_df,
                    prompt,
                )
                run_agent(agent, prompt, run_dir, timeout_seconds, model)
                if ground_truth_df is not None:
                    try:
                        score_run(run_dir, ground_truth_df, task_spec)
                    except Exception as exc:
                        (run_dir / "score_error.json").write_text(
                            json.dumps({"error": str(exc)}, indent=2), encoding="utf-8"
                        )
                completed += 1
                _set_job_status(batch_dir, state="running", completed=completed, current=current)
        _set_job_status(
            batch_dir,
            state="completed",
            completed=completed,
            current="Completed",
            finished=datetime.now().isoformat(),
        )
    except Exception as exc:
        _set_job_status(
            batch_dir,
            state="failed",
            completed=completed,
            current="Failed",
            error=str(exc),
            finished=datetime.now().isoformat(),
        )


def start_batch_job(
    batch_dir: Path,
    agents: list[str],
    run_count: int,
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame | None,
    prompt: str,
    timeout_seconds: int,
    model: str | None,
    task_spec: dict[str, Any],
) -> None:
    key = str(batch_dir.resolve())
    with JOB_LOCK:
        existing = JOBS.get(key, {})
        future = existing.get("future")
        if isinstance(future, Future) and not future.done():
            raise RuntimeError("This batch is already running.")
        _set_job_status(
            batch_dir,
            state="queued",
            total=len(agents) * run_count,
            completed=0,
            current="Queued",
            error=None,
        )
        future = EXECUTOR.submit(
            _run_batch_job,
            batch_dir,
            list(agents),
            int(run_count),
            train_df.copy(deep=True),
            evaluation_df.copy(deep=True),
            ground_truth_df.copy(deep=True) if ground_truth_df is not None else None,
            prompt,
            int(timeout_seconds),
            model,
            dict(task_spec),
        )
        JOBS[key]["future"] = future


def get_job_status(batch_dir: Path) -> dict[str, Any]:
    key = str(batch_dir.resolve())
    with JOB_LOCK:
        if key in JOBS:
            return {name: value for name, value in JOBS[key].items() if name != "future"}
    return _read_json(_status_path(batch_dir))
