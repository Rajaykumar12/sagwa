"""Dashboard query layer (PRD FR-26-FR-28) — plain, unit-testable functions
over `Run`/`Result` rows. Kept separate from `app.py` so this logic is
testable without a Streamlit runtime.
"""
from __future__ import annotations

import math
from pathlib import Path

from sagwa.clustering import cluster_run
from sagwa.storage import Result, Run, TraceStep


def _get_metric(result: Result, dotted_path: str):
    value = result.metrics_json or {}
    for part in dotted_path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def metric_trend_for_targets(session, target_names: list[str], metric_path: str) -> list[dict]:
    """One `{run_id, target_name, created_at, value}` point per run of any of
    `target_names`, chronological (FR-26), so versioned adapters (e.g. HotpotV1
    + HotpotV2) can share a trend. Runs with no case reporting `metric_path`
    are excluded, not zeroed; errored cases and NaN are skipped."""
    if not target_names:
        return []
    runs = (
        session.query(Run)
        .filter(Run.target_name.in_(target_names))
        .order_by(Run.created_at)
        .all()
    )
    points = []
    for run in runs:
        values = []
        for r in run.results:
            if r.error is not None:
                continue
            v = _get_metric(r, metric_path)
            if v is not None and not math.isnan(float(v)):
                values.append(float(v))
        if values:
            points.append({
                "run_id": run.id,
                "target_name": run.target_name,
                "created_at": run.created_at,
                "value": sum(values) / len(values),
            })
    return points


def economics_trend_for_targets(session, target_names: list[str]) -> list[dict]:
    """Chronological mean tokens, cost and latency per run across
    `target_names` (FR-27). `None` values are excluded from their mean rather
    than treated as 0; `mean_tokens` keeps free-tier runs (where `cost_usd` is
    None) charted."""
    if not target_names:
        return []
    runs = (
        session.query(Run)
        .filter(Run.target_name.in_(target_names))
        .order_by(Run.created_at)
        .all()
    )
    points = []
    for run in runs:
        tokens = [r.tokens for r in run.results if r.tokens is not None and r.error is None]
        costs = [r.cost_usd for r in run.results if r.cost_usd is not None]
        latencies = [r.latency_ms for r in run.results if r.error is None]
        points.append({
            "run_id": run.id,
            "target_name": run.target_name,
            "created_at": run.created_at,
            "mean_tokens": sum(tokens) / len(tokens) if tokens else None,
            "mean_cost_usd": sum(costs) / len(costs) if costs else None,
            "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        })
    return points


def available_gate_configs(
    search_roots: tuple[Path | str, ...] = (Path("config"), Path("benchmarks")),
) -> list[Path]:
    """Discovers `gates*.yaml` files for the dashboard's gate selector."""
    found: list[Path] = []
    for root in search_roots:
        root_path = Path(root)
        if root_path.is_dir():
            found.extend(sorted(root_path.glob("gates*.yaml")))
    default = Path("config/gates.yaml")
    return sorted(found, key=lambda p: (p != default, str(p)))


def run_failure_clusters(session, run_id: str, gates_config: dict):
    """Thin wrapper over `sagwa.clustering.cluster_run` — kept here so
    `app.py` doesn't need to import clustering internals directly."""
    return cluster_run(session, run_id, gates_config=gates_config)


def case_detail(session, run_id: str, case_id: str) -> dict | None:
    """Full detail for one case in one run (FR-28), including judge
    rationale when `sagwa.metrics.judge_metrics` populated it. Returns
    `None` if no matching `Result` exists."""
    result = (
        session.query(Result)
        .filter(Result.run_id == run_id, Result.case_id == case_id)
        .one_or_none()
    )
    if result is None:
        return None
    judge = _get_metric(result, "judge") or {}
    return {
        "case_id": result.case_id,
        "input": result.input,
        "output": result.output,
        "context": result.context,
        "error": result.error,
        "metrics_json": result.metrics_json,
        "judge_score": judge.get("score"),
        "judge_rationale": judge.get("rationale"),
    }


# --- Agent traces (PRD FR-36) ---------------------------
# Everything below returns plain dicts, not ORM rows: sessions expire their
# objects on commit, and the Streamlit layer reads them after it closes.


def agentic_runs(session) -> list[dict]:
    """Runs that recorded at least one trajectory step, newest first."""
    rows = (
        session.query(Run.id, Run.target_name, Run.created_at)
        .join(Result, Result.run_id == Run.id)
        .join(TraceStep, TraceStep.result_id == Result.id)
        .distinct()
        .order_by(Run.created_at.desc())
        .all()
    )
    return [{"run_id": r.id, "target_name": r.target_name, "created_at": r.created_at} for r in rows]


def run_cases(session, run_id: str, only_failed: bool = False) -> list[dict]:
    """One row per case of a run, with the outcome needed to pick a trace.
    `success` is `task.success` (None for a case without success criteria);
    `only_failed` keeps cases where it is False or the case itself errored."""
    results = session.query(Result).filter(Result.run_id == run_id).order_by(Result.case_id).all()
    rows = []
    for r in results:
        task = _get_metric(r, "task") or {}
        row = {
            "result_id": r.id, "case_id": r.case_id, "success": task.get("success"),
            "failed": task.get("failed", []), "steps": len(r.trace_steps),
            "step_errors": sum(1 for s in r.trace_steps if s.error), "tokens": r.tokens,
            "latency_ms": r.latency_ms, "error": r.error,
        }
        if only_failed and not (row["success"] is False or r.error):
            continue
        rows.append(row)
    return rows


def load_trace(session, result_id: str) -> list[dict]:
    """A case's trajectory in step order (`seq`)."""
    steps = session.query(TraceStep).filter(TraceStep.result_id == result_id).order_by(TraceStep.seq).all()
    return [
        {"seq": s.seq, "step_type": s.step_type, "name": s.name, "input": s.input, "output": s.output,
         "latency_ms": s.latency_ms, "tokens": s.tokens, "cost_usd": s.cost_usd, "error": s.error,
         "metadata": s.metadata_json or {}}
        for s in steps
    ]


def trace_summary(steps: list[dict]) -> list[dict]:
    """Per-agent and per-tool roll-up of a trajectory: how many steps each
    took, and their latency, tokens, cost and errors. In order of first
    appearance. A total of `None` means no step of that kind reported it."""
    rollup: dict[tuple, dict] = {}
    for s in steps:
        key = (s["step_type"], s["name"])
        row = rollup.setdefault(key, {"step_type": key[0], "name": key[1], "steps": 0, "errors": 0,
                                      "latency_ms": None, "tokens": None, "cost_usd": None})
        row["steps"] += 1
        row["errors"] += bool(s["error"])
        for field in ("latency_ms", "tokens", "cost_usd"):
            if s[field] is not None:
                row[field] = (row[field] or 0) + s[field]
    return list(rollup.values())
