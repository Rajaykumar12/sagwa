"""`sagwa run|diff|gate` — see PRD.md §5.3, §5.6, §5.8."""
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import typer

from sagwa.adapters.base import TargetAdapter
from sagwa.adapters.stub import StubAdapter
from sagwa.datasets import DatasetError, load_golden_set
from sagwa.clustering import cluster_run
from sagwa.diff import diff_runs, format_table
from sagwa.gate import GateConfigError, evaluate_gate, load_gate_config, load_regression_config
from sagwa.metrics import compute_agent_metrics, compute_metrics
from sagwa.runner import run_cases
from sagwa.storage import Result, Run, TraceStep, get_session

app = typer.Typer()

# The only built-in, zero-config target. Any other target pipeline is
# plugged in via a dynamic `module.path:ClassName` import (see
# `_load_adapter_class`) — Sagwa's core never needs to know about it, so
# integrating a new ML project never requires editing this file.
BUILTIN_ADAPTERS: dict[str, Callable[[], TargetAdapter]] = {
    "stub": StubAdapter,
}


def _load_adapter_class(target: str) -> Callable[[], TargetAdapter]:
    """Resolves `target` to an adapter factory: a built-in name, or a
    `module.path:ClassName` string pointing at any class implementing
    `TargetAdapter` (PRD FR-3a — "zero required changes to the target's own
    codebase" cuts both ways: zero required changes to Sagwa's, either).
    See examples/adapters/README.md for a worked example."""
    if target in BUILTIN_ADAPTERS:
        return BUILTIN_ADAPTERS[target]
    if ":" not in target:
        raise ValueError(
            f"Unknown target '{target}'. Built-ins: {', '.join(BUILTIN_ADAPTERS)}. "
            "To use your own adapter, pass --target 'module.path:ClassName' "
            "(see examples/adapters/README.md)."
        )
    # So a module path relative to the current project's own root resolves,
    # the same way `python -m` would, when invoked via the installed `sagwa`
    # console script (whose own location is not the caller's project root).
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    module_path, class_name = target.split(":", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def _git_sha(repo_path: str | Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_path, text=True
        ).strip()
    except subprocess.CalledProcessError:
        return None


def _sagwa_git_sha() -> str:
    repo_root = Path(__file__).resolve().parent.parent
    return _git_sha(repo_root) or "unknown"


def _dataset_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.command()
def run(
    target: str = typer.Option(
        ..., help="Built-in name (e.g. 'stub') or 'module.path:ClassName' for your own adapter"
    ),
    dataset: Path = typer.Option(..., help="Path to a golden-set JSONL file"),
    concurrency: int = typer.Option(5, help="Max concurrent adapter calls (PRD FR-5)"),
    resume: str = typer.Option(
        None, help="Resume an interrupted run id: re-runs only its missing cases"
    ),
    output_json: Path = typer.Option(
        None, "--json", help="Write the run id and counts here (so CI needn't scrape stdout)"
    ),
):
    """Run a golden set against a target pipeline (PRD FR-4).

    Results are written per case as they complete, not in one batch at the end:
    a run killed by a suspend, a dropped connection or an exhausted API quota
    keeps everything it already paid for, and `--resume` finishes the rest.
    """
    try:
        cases = load_golden_set(dataset)
    except DatasetError as e:
        typer.echo(str(e))
        raise typer.Exit(1)

    try:
        adapter = _load_adapter_class(target)()
    except ValueError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    except (ImportError, AttributeError) as e:
        typer.echo(f"Could not load adapter '{target}': {e}")
        raise typer.Exit(1)
    except KeyError as e:
        # A custom adapter's __init__ reading a required env var directly
        # raises a bare KeyError if it's unset — translate that into an
        # actionable message rather than a stack trace.
        typer.echo(f"Missing required environment variable for target '{target}': {e}")
        raise typer.Exit(1)

    run_id = None
    if resume is not None:
        with get_session() as session:
            run_row = session.get(Run, resume)
            if run_row is None:
                typer.echo(f"Unknown run id: {resume}")
                raise typer.Exit(1)
            done = {case_id for (case_id,) in session.query(Result.case_id).filter(Result.run_id == resume)}
            cases = [case for case in cases if case.id not in done]
            run_row.status = "running"
            typer.echo(f"Resuming run {resume}: {len(done)} case(s) already stored, {len(cases)} to go")
        run_id = resume

    run_id, outcomes = execute_run(adapter, target, dataset, cases, concurrency=concurrency, run_id=run_id)
    failed = [o for o in outcomes if o.error is not None]

    with get_session() as session:
        total = session.query(Result).filter(Result.run_id == run_id).count()
        errored = session.query(Result).filter(Result.run_id == run_id, Result.error.isnot(None)).count()

    typer.echo(
        f"Run {run_id}: {total} case(s) against target '{target}'"
        + (f" ({errored} failed)" if errored else "")
    )
    if output_json is not None:
        output_json.write_text(
            json.dumps(
                {"run_id": run_id, "target": target, "dataset": str(dataset),
                 "cases": total, "errored": errored, "ran_now": len(outcomes),
                 "failed_now": len(failed)},
                indent=2,
            )
        )


def execute_run(adapter, target: str, dataset: Path, cases, concurrency: int = 5, run_id: str | None = None):
    """Runs `cases` through `adapter` and stores every result as it completes;
    the body of `sagwa run`, callable from code (`sagwa improve` runs candidate
    prompt versions through it). Creates a new `Run` unless `run_id` names one
    to add to. Returns `(run_id, outcomes)`."""
    if run_id is None:
        with get_session() as session:
            run_row = Run(
                sagwa_git_sha=_sagwa_git_sha(),
                target_pipeline_git_sha=_target_pipeline_git_sha(adapter),
                target_name=target,
                model=_run_model_label(adapter),
                dataset_path=str(dataset),
                dataset_sha256=_dataset_sha256(dataset),
                prompt_version=_run_prompt_version(adapter),
                target_config_json=_run_target_config(adapter),
                status="running",
            )
            session.add(run_row)
            session.flush()  # populate run_row.id
            run_id = run_row.id

    def _persist(outcome) -> None:
        """Called once per finished case, from the runner's collecting thread."""
        if outcome.error is not None:
            row = Result(
                run_id=run_id,
                case_id=outcome.case.id,
                input=outcome.case.input,
                output="",
                latency_ms=0,
                error=outcome.error,
            )
        else:
            result = outcome.result
            row = Result(
                run_id=run_id,
                case_id=outcome.case.id,
                input=outcome.case.input,
                output=result.answer,
                context=result.context,
                latency_ms=result.latency_ms,
                tokens=result.tokens,
                cost_usd=result.cost_usd,
                metrics_json={**compute_metrics(outcome.case, result.answer, result.context),
                              **compute_agent_metrics(outcome.case, result)},
                trace_steps=[
                    TraceStep(
                        seq=seq, step_type=step.step_type, name=step.name, input=step.input,
                        output=step.output, latency_ms=step.latency_ms, tokens=step.tokens,
                        cost_usd=step.cost_usd, error=step.error, metadata_json=step.metadata,
                    )
                    for seq, step in enumerate(result.trajectory)
                ],
            )
        with get_session() as session:
            session.add(row)

    outcomes = run_cases(adapter, cases, max_concurrency=concurrency, on_outcome=_persist)
    with get_session() as session:
        session.get(Run, run_id).status = "completed"
    return run_id, outcomes


def _target_pipeline_git_sha(adapter: TargetAdapter) -> str | None:
    """Pin the target pipeline's own git SHA when it's an external,
    independently-versioned repo (PRD FR-7a). Duck-types on an optional
    `repo_path` attribute — any adapter for a git-versioned target can
    expose one; adapters that don't (e.g. `stub`) simply get `None` here."""
    repo_path = getattr(adapter, "repo_path", None)
    if repo_path is None:
        return None
    return _git_sha(repo_path)


def _run_model_label(adapter: TargetAdapter) -> str:
    """Duck-types on an optional `model_label` attribute, the same
    convention `_target_pipeline_git_sha` uses for `repo_path` — an adapter
    for a target with no single static model id (e.g. one that routes
    per-query across model tiers) can set this in its own `__init__`
    instead of Sagwa's core needing to special-case it by name."""
    return getattr(adapter, "model_label", "n/a")


def _run_prompt_version(adapter: TargetAdapter) -> str | None:
    """Duck-types on an optional `prompt_versions` dict (prompt name ->
    version), like `model_label`: an adapter whose prompts come from a
    `sagwa.prompts.PromptStore` records exactly which versions a run used."""
    versions = getattr(adapter, "prompt_versions", None)
    if not versions:
        return None
    from sagwa.prompts import format_versions

    return format_versions(versions)


def _run_target_config(adapter: TargetAdapter) -> dict | None:
    """Optional duck-typed `target_config` dict (e.g. tool names/descriptions)
    so `sagwa rootcause` can cite configuration overlaps when diagnosing."""
    cfg = getattr(adapter, "target_config", None)
    return cfg if isinstance(cfg, dict) and cfg else None


@app.command()
def diff(
    baseline: str = typer.Option(..., help="Baseline run id"),
    candidate: str = typer.Option(..., help="Candidate run id"),
    gates_config: Path = typer.Option(
        Path("config/gates.yaml"), help="Gate thresholds config, also used as the pass/fail definition for flips"
    ),
    output_json: Path = typer.Option(None, "--json", help="Write machine-readable JSON here (PRD FR-19)"),
):
    """Diff two runs (PRD FR-16..FR-19)."""
    with get_session() as session:
        if session.get(Run, baseline) is None:
            typer.echo(f"Unknown baseline run id: {baseline}")
            raise typer.Exit(1)
        if session.get(Run, candidate) is None:
            typer.echo(f"Unknown candidate run id: {candidate}")
            raise typer.Exit(1)

        try:
            gates = load_gate_config(gates_config) if gates_config.exists() else {}
        except GateConfigError as e:
            typer.echo(str(e))
            raise typer.Exit(1)

        result = diff_runs(session, baseline, candidate, gates_config=gates)

    typer.echo(format_table(result))
    if output_json is not None:
        output_json.write_text(json.dumps(result.to_dict(), indent=2))


@app.command()
def migrate():
    """Create or upgrade the run-history schema (`alembic upgrade head`).

    Exists so the schema can be prepared from an *installed* sagwa, where the
    repo root's `alembic.ini` and `migrations/` aren't available — which is the
    case for the GitHub Action running inside another team's repo.
    """
    from alembic import command
    from alembic.config import Config

    repo_migrations = Path("migrations")
    packaged = Path(__file__).parent / "_migrations"
    script_location = repo_migrations if repo_migrations.is_dir() else packaged
    if not script_location.is_dir():
        typer.echo(
            "Could not find the migrations directory — expected ./migrations "
            f"or {packaged}. Reinstall sagwa, or run from the repo root."
        )
        raise typer.Exit(1)

    config = Config()
    config.set_main_option("script_location", str(script_location))
    # migrations/env.py reads DATABASE_URL itself, so nothing to pass here.
    command.upgrade(config, "head")
    typer.echo(f"Schema up to date ({script_location}).")


@app.command()
def gate(
    run_id: str = typer.Option(..., help="Run id to gate"),
    config: Path = typer.Option(Path("config/gates.yaml"), help="Gate thresholds config"),
    baseline: str = typer.Option(
        None, help="Also fail on a significant regression against this baseline run id"
    ),
    require_calibrated_judge: bool = typer.Option(
        False,
        "--require-calibrated-judge",
        help="Refuse to gate if judge.score lacks a calibration record meeting --min-judge-kappa (PRD FR-15)",
    ),
    min_judge_kappa: float = typer.Option(
        0.70, "--min-judge-kappa", help="Minimum Cohen's kappa required for judge.score calibration"
    ),
    output_json: Path = typer.Option(None, "--json", help="Write machine-readable JSON here"),
):
    """Gate a run against configured thresholds (PRD FR-23..FR-25).

    Without `--baseline` this checks absolute thresholds only, exactly as
    before. With it, each configured metric must ALSO not have regressed
    significantly against that run — which is the question a PR actually
    raises ("is this worse than main?", PRD G2 + G4).
    """
    from sagwa.judge.calibration import CalibrationRequired

    try:
        gates = load_gate_config(config)
        regression_config = load_regression_config(config)
    except GateConfigError as e:
        typer.echo(str(e))
        raise typer.Exit(1)

    with get_session() as session:
        if session.get(Run, run_id) is None:
            typer.echo(f"Unknown run id: {run_id}")
            raise typer.Exit(1)
        if baseline is not None and session.get(Run, baseline) is None:
            typer.echo(f"Unknown baseline run id: {baseline}")
            raise typer.Exit(1)
        try:
            result = evaluate_gate(
                session,
                run_id,
                gates,
                baseline_run_id=baseline,
                regression_config=regression_config,
                require_calibrated_judge=require_calibrated_judge,
                min_judge_kappa=min_judge_kappa,
            )
        except CalibrationRequired as e:
            typer.echo(str(e))
            raise typer.Exit(1)

    typer.echo(result.to_markdown())
    if output_json is not None:
        output_json.write_text(json.dumps(result.to_dict(), indent=2))
    if not result.passed:
        raise typer.Exit(1)


@app.command()
def cluster(
    run_id: str = typer.Option(..., help="Run id to cluster failing cases for"),
    gates_config: Path = typer.Option(Path("config/gates.yaml"), help="Gate thresholds config (pass/fail definition)"),
    min_cluster_size: int = typer.Option(3, help="HDBSCAN min_cluster_size (PRD FR-20)"),
    output_json: Path = typer.Option(None, "--json", help="Write machine-readable JSON here"),
):
    """Cluster a run's failing cases and auto-label each cluster (PRD FR-20..FR-22)."""
    if min_cluster_size < 2:
        typer.echo(f"--min-cluster-size must be >= 2 (a single case isn't a cluster), got {min_cluster_size}")
        raise typer.Exit(1)

    try:
        gates = load_gate_config(gates_config) if gates_config.exists() else {}
    except GateConfigError as e:
        typer.echo(str(e))
        raise typer.Exit(1)

    with get_session() as session:
        if session.get(Run, run_id) is None:
            typer.echo(f"Unknown run id: {run_id}")
            raise typer.Exit(1)
        clusters = cluster_run(session, run_id, gates_config=gates, min_cluster_size=min_cluster_size)

    if not clusters:
        typer.echo(f"No failing cases found for run {run_id} (per {gates_config}).")
    for c in clusters:
        typer.echo(f"[{c.cluster_id}] size={c.size} label={c.label!r} cases={c.case_ids}")

    if output_json is not None:
        output_json.write_text(json.dumps([c.to_dict() for c in clusters], indent=2))


@app.command()
def improve(
    target: str = typer.Option(..., help="Prompt-store adapter, 'module.path:ClassName' (see sagwa/improve/graph.py)"),
    dataset: Path = typer.Option(..., help="Golden set to evaluate on"),
    gates_config: Path = typer.Option(Path("config/gates.agentic.yaml"), help="Gate config: no gated metric may regress"),
    primary: str = typer.Option("task.success", help="Metric that must improve significantly"),
    max_iterations: int = typer.Option(3, help="Revise-and-evaluate rounds at most"),
    baseline_run: str = typer.Option(None, help="Reuse this stored run as the baseline instead of evaluating"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Propose a revision and stop: no new version, no runs"),
    yes: bool = typer.Option(False, "--yes", help="Make an accepted revision current without asking"),
    concurrency: int = typer.Option(2, help="Max concurrent adapter calls"),
    output_json: Path = typer.Option(None, "--json", help="Write the final state here"),
):
    """Evaluate, diagnose, revise one prompt, re-evaluate, and keep the
    revision only if `primary` improved significantly with no gated metric
    regressing (PRD FR-39). Changes prompt text only, as new
    versions in the target's prompt store."""
    import os

    from sagwa.improve.graph import improve as run_improve

    if not os.environ.get("GROQ_API_KEY"):
        typer.echo("sagwa improve needs GROQ_API_KEY: an LLM writes the prompt revisions.")
        raise typer.Exit(1)
    try:
        adapter_cls = _load_adapter_class(target)
        cases = load_golden_set(dataset)
        gates = load_gate_config(gates_config)
    except (ValueError, ImportError, AttributeError, DatasetError, GateConfigError) as e:
        typer.echo(str(e))
        raise typer.Exit(1)

    from sagwa.judge.harness import groq_llm_call

    try:
        state = run_improve(
            adapter_cls=adapter_cls, target=target, dataset=dataset, cases=cases, gates_config=gates,
            llm_call=groq_llm_call(os.environ.get("SAGWA_IMPROVE_MODEL")),
            approve=(lambda question: True) if yes else (lambda question: typer.confirm(question, default=False)),
            max_iterations=max_iterations, dry_run=dry_run, baseline_run_id=baseline_run, primary=primary,
            concurrency=concurrency,
        )
    except ValueError as e:
        typer.echo(str(e))
        raise typer.Exit(1)

    for line in state.get("log", []):
        typer.echo(line)
    typer.echo(f"\n{state.get('outcome', '')}")
    if output_json is not None:
        output_json.write_text(json.dumps(state, indent=2, default=str))


@app.command("mcp")
def mcp_serve():
    """Serve Sagwa's tools over MCP on stdio (PRD FR-40), for
    an MCP client to launch as a subprocess. Needs the `mcp` extra."""
    try:
        from sagwa.mcp.server import mcp
    except ImportError as e:
        typer.echo(f"sagwa mcp needs the `mcp` extra (pip install 'sagwa[mcp]'): {e}")
        raise typer.Exit(1)
    mcp.run()


@app.command()
def rootcause(
    run_id: str = typer.Option(..., help="Agentic run id whose failing cases to diagnose"),
    baseline: str = typer.Option(
        None, help="Known-good run of the same golden set, compared case by case (needed to see skipped steps)"
    ),
    output_json: Path = typer.Option(None, "--json", help="Write machine-readable JSON here"),
):
    """Group an agentic run's failing cases by root cause, from a closed
    taxonomy (PRD FR-38): INFINITE_RETRY, BUDGET_EXHAUSTED,
    SCOPE, HANDOFF, TOOL_SELECTION, PLANNING, GROUNDING, UNKNOWN."""
    from sagwa.rootcause import format_report, root_causes

    with get_session() as session:
        for rid in [run_id] + ([baseline] if baseline else []):
            if session.get(Run, rid) is None:
                typer.echo(f"Unknown run id: {rid}")
                raise typer.Exit(1)
        causes = root_causes(session, run_id, baseline_run_id=baseline)

    typer.echo(format_report(causes))
    if output_json is not None:
        output_json.write_text(json.dumps([c.to_dict() for c in causes], indent=2))


@app.command()
def dashboard(port: int = typer.Option(8501, help="Port to serve the Streamlit dashboard on")):
    """Launch the Streamlit dashboard (PRD FR-26..FR-28)."""
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run(["streamlit", "run", str(app_path), "--server.port", str(port)])


if __name__ == "__main__":
    app()
