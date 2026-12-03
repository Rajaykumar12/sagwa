"""Run history schema (PRD FR-6, FR-7, FR-7a).

Runs are immutable and append-only: nothing here is ever updated in place
after a run completes (NFR "Auditability").
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)

    # Reproducibility (FR-7, FR-7a): both repos version independently, so a
    # regression could originate on either side — pin both git SHAs.
    sagwa_git_sha: Mapped[str] = mapped_column(String)
    target_pipeline_git_sha: Mapped[str | None] = mapped_column(String, nullable=True)

    target_name: Mapped[str] = mapped_column(String)
    model: Mapped[str] = mapped_column(String)
    dataset_path: Mapped[str] = mapped_column(String)
    dataset_sha256: Mapped[str] = mapped_column(String)
    prompt_version: Mapped[str | None] = mapped_column(String, nullable=True)
    target_config_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)

    status: Mapped[str] = mapped_column(String, default="running")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    results: Mapped[list["Result"]] = relationship(back_populates="run")


class Result(Base):
    __tablename__ = "results"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"))
    case_id: Mapped[str] = mapped_column(String)

    input: Mapped[str] = mapped_column(String)
    output: Mapped[str] = mapped_column(String)
    context: Mapped[str | None] = mapped_column(String, nullable=True)

    latency_ms: Mapped[int] = mapped_column(Integer)
    tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Populated by the metrics layer (Week 3-6) — empty dict until then.
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    trace_id: Mapped[str | None] = mapped_column(String, nullable=True)

    # Set when the adapter call for this case raised, instead of aborting
    # the whole run (sagwa/runner). Non-null `error` means `output`/`context`
    # are empty and `metrics_json` was never computed for this case.
    error: Mapped[str | None] = mapped_column(String, nullable=True)

    run: Mapped["Run"] = relationship(back_populates="results")
    trace_steps: Mapped[list["TraceStep"]] = relationship(
        back_populates="result", order_by="TraceStep.seq"
    )

    def to_agent_run(self):
        """This stored case as the `AgentRun` its adapter returned, trajectory
        included, so trajectory metrics can be (re)computed from storage at
        any time, with no model call."""
        from sagwa.adapters.base import AgentRun, AgentStep

        return AgentRun(
            answer=self.output, context=self.context, latency_ms=self.latency_ms,
            tokens=self.tokens, cost_usd=self.cost_usd,
            trajectory=[AgentStep(s.step_type, s.name, input=s.input, output=s.output, latency_ms=s.latency_ms,
                                  tokens=s.tokens, cost_usd=s.cost_usd, error=s.error,
                                  metadata=s.metadata_json or {})
                        for s in self.trace_steps],
        )


class TraceStep(Base):
    """One step of an agentic case's trajectory (PRD FR-30).

    Normalized, one row per step, rather than a JSON blob on `results`, so
    trajectory metrics and the trace viewer can query steps directly. A
    non-agentic case has no rows here. `Result.trace_id` stays reserved for an
    external tracing system (ADR-0002); steps join on `result_id`."""

    __tablename__ = "trace_steps"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    result_id: Mapped[str] = mapped_column(ForeignKey("results.id"), index=True)
    seq: Mapped[int] = mapped_column(Integer)  # 0-based position in the trajectory
    step_type: Mapped[str] = mapped_column(String)  # "agent" | "tool" | "handoff"
    name: Mapped[str] = mapped_column(String)

    input: Mapped[str | None] = mapped_column(String, nullable=True)
    output: Mapped[str | None] = mapped_column(String, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str | None] = mapped_column(String, nullable=True)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)

    result: Mapped["Result"] = relationship(back_populates="trace_steps")
