"""Streamlit dashboard (PRD FR-26..FR-28) — rendering only; all the actual
querying/aggregation lives in `queries.py` (unit-tested independently).
Launched via `sagwa dashboard` (see `sagwa/cli.py`), or directly with
`streamlit run sagwa/dashboard/app.py`.
"""
import streamlit as st

from sagwa.dashboard.queries import (agentic_runs, available_gate_configs, case_detail, economics_trend_for_targets,
                                     load_trace, metric_trend_for_targets, run_cases, run_failure_clusters,
                                     trace_summary)
from sagwa.dashboard.trace_view import render_trace
from sagwa.gate import load_gate_config
from sagwa.storage import Run, get_session

st.set_page_config(page_title="Sagwa", layout="wide")
st.title("Sagwa: eval run dashboard")

with get_session() as session:
    target_names = sorted({row[0] for row in session.query(Run.target_name).distinct()})

if not target_names:
    st.info("No runs recorded yet. Run `sagwa run --target ... --dataset ...` first.")
    st.stop()

overview_tab, traces_tab = st.tabs(["Overview", "Agent traces"])

with overview_tab:
    selected_targets = st.multiselect(
        "Target pipeline(s) (select multiple to compare versions on one trend)",
        target_names,
        default=[target_names[0]],
    )

    st.header("Metric trends")
    metric_path = st.text_input("Metric path (dotted, e.g. 'reference.fuzzy_match' or 'judge.score')", "reference.fuzzy_match")
    with get_session() as session:
        points = metric_trend_for_targets(session, selected_targets, metric_path)
    if points:
        st.line_chart(
            {
                "created_at": [p["created_at"] for p in points],
                metric_path: [p["value"] for p in points],
                "target": [p["target_name"] for p in points],
            },
            x="created_at",
            y=metric_path,
            color="target" if len(selected_targets) > 1 else None,
        )
    else:
        st.write(f"No runs of {selected_targets or ['(none)']} have any case reporting '{metric_path}'.")

    st.header("Tokens, cost & latency trends")
    with get_session() as session:
        econ_points = economics_trend_for_targets(session, selected_targets)
    if econ_points:
        has_cost = any(p["mean_cost_usd"] is not None for p in econ_points)
        has_tokens = any(p["mean_tokens"] is not None for p in econ_points)
        series = ["mean_latency_ms"] + (["mean_tokens"] if has_tokens else []) + (["mean_cost_usd"] if has_cost else [])
        if len(selected_targets) > 1:
            # `color=` groups by target only with a single y column, so each
            # measure gets its own chart with one line per target.
            for key in series:
                # A target that never reports `key` (e.g. no tokens) is left
                # out of that chart rather than plotted as empty rows.
                pts = [p for p in econ_points if p[key] is not None]
                st.line_chart(
                    {
                        "created_at": [p["created_at"] for p in pts],
                        key: [p[key] for p in pts],
                        "target": [p["target_name"] for p in pts],
                    },
                    x="created_at",
                    y=key,
                    color="target",
                )
        else:
            chart_data: dict[str, list] = {"created_at": [p["created_at"] for p in econ_points]}
            for key in series:
                chart_data[key] = [p[key] for p in econ_points]
            st.line_chart(chart_data, x="created_at")

    st.header("Failure clusters")
    with get_session() as session:
        runs_for_clusters = (
            session.query(Run)
            .filter(Run.target_name.in_(selected_targets))
            .order_by(Run.created_at.desc())
            .all()
            if selected_targets
            else []
        )
        run_options = [(r.id, f"{r.target_name} · {r.id[:8]} · {r.created_at:%Y-%m-%d %H:%M}") for r in runs_for_clusters]
    if run_options:
        run_id, _ = st.selectbox("Run", run_options, format_func=lambda opt: opt[1])
        gate_paths = [str(p) for p in available_gate_configs()]
        gate_choice = st.selectbox("Gate config (pass/fail definition)", gate_paths + ["(none)"])
        gates = load_gate_config(gate_choice) if gate_choice != "(none)" else {}
        with get_session() as session:
            clusters = run_failure_clusters(session, run_id, gates)

        if not clusters:
            st.write("No failing cases for this run (per the current pass/fail config).")
        for c in sorted(clusters, key=lambda c: c.size, reverse=True):
            with st.expander(f"[{c.cluster_id}] {c.label} — {c.size} case(s)"):
                for case_id in c.case_ids:
                    with get_session() as session:
                        detail = case_detail(session, run_id, case_id)
                    if detail is None:
                        continue
                    st.markdown(f"**{case_id}**")
                    st.text(f"input: {detail['input']}")
                    st.text(f"output: {detail['output']}")
                    if detail["judge_rationale"]:
                        st.text(f"judge score: {detail['judge_score']}  |  rationale: {detail['judge_rationale']}")

with traces_tab:
    # Runs -> Cases -> Trace (PRD FR-36).
    with get_session() as session:
        runs = agentic_runs(session)
    if not runs:
        st.info("No agentic runs yet: no run has recorded trajectory steps.")
    else:
        run = st.selectbox("Agentic run", runs, key="trace_run",
                           format_func=lambda r: f"{r['target_name'].split(':')[-1]} · {r['run_id'][:8]} · "
                                                 f"{r['created_at']:%Y-%m-%d %H:%M}")
        only_failed = st.checkbox("Only cases where task.success is false (or the case errored)", key="trace_failed")
        with get_session() as session:
            cases = run_cases(session, run["run_id"], only_failed=only_failed)
        if not cases:
            st.write("No cases match.")
        else:
            st.dataframe(
                [{"case": c["case_id"], "success": c["success"], "failed": ", ".join(c["failed"]),
                  "steps": c["steps"], "step errors": c["step_errors"], "tokens": c["tokens"],
                  "latency_ms": c["latency_ms"], "case error": (c["error"] or "")[:60]} for c in cases],
                hide_index=True, use_container_width=True)
            picked = st.selectbox("Case", cases, key="trace_case",
                                  format_func=lambda c: f"{c['case_id']}  {'✓' if c['success'] else '✗' if c['success'] is False else '·'}"
                                                        f"  {c['steps']} steps")
            with get_session() as session:
                steps = load_trace(session, picked["result_id"])
                detail = case_detail(session, run["run_id"], picked["case_id"])
            st.markdown(f"**Question:** {detail['input']}")
            render_trace(st, steps, trace_summary(steps), detail)
