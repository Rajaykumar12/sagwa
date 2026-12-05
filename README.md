# Sagwa

**CI/CD and observability for evaluating and continuously improving LLM and agentic systems.** Run a golden dataset against any prompt, model, pipeline or agent, and fail the PR when quality regresses, the way a failing unit test would. For agents, Sagwa evaluates what the agent *did*, not just what it answered.

Python 3.11+ · Typer CLI · SQLAlchemy/Alembic (SQLite by default) · Apache 2.0 · early alpha

## Why

Most teams ship LLM changes on vibes: tweak a prompt, skim five outputs, merge. Quality regresses silently, and there is no record of when or why. Sagwa is the missing test layer:

1. **Golden set**: a versioned JSONL file, reviewed like code.
2. **Run** it against your pipeline through a small adapter and get per-case metrics.
3. **Diff** two runs with statistical significance, not eyeballing.
4. **Gate** CI so a regressing PR fails.
5. **Cluster** the failures to see systemic issues.
6. **For agents:** store every step, score the trajectory, see each case's trace, and name the root cause of failures.
7. **Improve** a prompt with a guarded loop that keeps a revision only if it is a significant improvement.

## It catches real regressions

On HotpotQA, a plausible cost-cutting change (retrieve 1 paragraph instead of 3, drop the "say I don't know" instruction) was caught by `sagwa diff`:

| Metric | v1 | v2 | Δ |
|---|---|---|---|
| exact match | 0.489 | 0.149 | **−0.340** |
| RAGAS faithfulness | 0.630 | 0.300 | **−0.330** |
| ROUGE-L | 0.549 | 0.329 | **−0.220** |

21 cases flipped pass→fail, none the other way. Evidence is in `benchmarks/out/`.

The same run shows why one metric is not enough: the LLM judge scored the *worse* version **0.22 higher**, rewarding fluent, ungrounded answers. Reference metrics, RAGAS and the judge disagreed in direction, so Sagwa gates on several at once.

### On a real agent framework: crewAI issue #8560

To check Sagwa on a popular open-source framework rather than its own reference agent, it replayed a real, since-fixed crewAI bug ([#8560](https://github.com/crewAIInc/crewAI/issues/8560)). In crewAI 1.15.30, an agent with custom prompt templates and native tool calling gets its task twice, plus instructions for a text-based tool-use format it isn't using. 1.15.31 fixed it, and that fix is the only change to the prompt code between the two releases.

The same agent (`examples/crewai_agent/`: four support tools, `gpt-oss-20b` on Groq) answered all 41 agentic cases on each version, with nothing else changed:

| Metric (per case) | 1.15.30 (bug) | 1.15.31 (fix) | Sagwa's verdict |
|---|---|---|---|
| task success | 0.85 | 0.875 | −0.025, **not significant** |
| tokens | 1,985 | 1,527 | **+30%, significant**; higher on 39 of 40 paired cases |
| steps | 2.60 | 2.33 | **+0.275, significant** |
| tool calls | 1.60 | 1.33 | **+0.275, significant** |
| latency | 9.6 s | 5.8 s | **+3.8 s, significant** (runs on different nights, so partly Groq load) |

- **The bug cost money, not correctness.** The model ignored the stray instructions and called tools normally, so answers didn't get worse; it paid for the duplicated prompt (a steady 100–125 tokens even on tool-free questions) and made extra tool calls on multi-step ones (one question: 6 steps against 3, 5.5K tokens against 2K). Sagwa reported both halves: the cost as significant, the success change as noise.
- **The CI gate blocks the buggy version.** `sagwa gate --baseline`, with the fixed version as the baseline, fails 1.15.30 on two significant regressions: steps and per-case tokens. That's the check a PR downgrading crewAI would hit.
- **Root cause didn't blame the version** for any failure the two versions share.

**Limits of this evidence:** the bug was already known and chosen for the replay, so this shows Sagwa *measuring* a real regression, not discovering one. It's one model, on a golden set and tools written for Sagwa, with the agent configured to take the buggy path. A model that followed the stray instructions could also lose correctness, and this run can't show that. The replay also exposed two gaps in Sagwa, both fixed: crewAI stopping a looping agent was recorded as a crash, and the agent gate couldn't see a token regression. To reproduce, see the docstring in `examples/crewai_agent/adapter.py`.

## Quickstart

```bash
git clone https://github.com/Rajaykumar12/sagwa && cd sagwa
pip install -e ".[metrics,judge,clustering,dashboard,dev]"
cp .env.example .env          # add GROQ_API_KEY for judge and RAGAS metrics
alembic upgrade head          # required on a fresh clone (or: sagwa migrate)
pytest
sagwa run --target stub --dataset golden_sets/example.jsonl
```

`sagwa.db` existing does not mean it is migrated. Skipping the migration fails with `no such table: runs`. Judge and RAGAS metrics need `GROQ_API_KEY`; without it they are not computed.

## Evaluate your own pipeline

Write one small adapter class per pipeline. It can live anywhere, not in this repo:

```python
import time
from sagwa.adapters.base import AdapterResult

class SupportTriageAdapter:
    name = "support-triage"

    def run(self, case_input: str) -> AdapterResult:
        start = time.perf_counter()
        result = my_pipeline.classify(case_input)      # your real call
        return AdapterResult(
            answer=result.label,
            context=None,                              # retrieved context, if any
            latency_ms=int((time.perf_counter() - start) * 1000),
            tokens=None,                               # None if you don't track it
            cost_usd=None,
        )
```

Optional attributes: `repo_path` pins your pipeline's git SHA into the run, and `model_label` names the model for routed pipelines. See [examples/adapters/README.md](examples/adapters/README.md).

Then write a golden set, one case per line. `task_type` is `rag_qa`, `summarization` or `classification`. `expected_output` or `expected_labels` are optional; cases without either still get safety flags and a judge score.

```jsonl
{"id": "t-001", "input": "My invoice shows double charges.", "expected_labels": ["billing"], "task_type": "classification", "tags": ["billing"]}
```

Run it. The module path resolves like `python -m`, from your working directory:

```bash
sagwa run --target my_adapters.support_triage:SupportTriageAdapter --dataset golden_sets/support_triage.jsonl
```

## Evaluate an agent

An agent adapter returns an `AgentRun`: the usual answer fields plus the steps that produced them. Plain adapters keep working unchanged.

```python
from sagwa.adapters.base import AgentRun, AgentStep

class SupportAgent:
    name = "support-agent"

    def run(self, case_input: str) -> AgentRun:
        steps = [AgentStep("agent", "planner", input=case_input, output=plan, tokens=380),
                 AgentStep("tool", "order_db", input=sql, output=rows, metadata={"arguments": {"sql": sql}}),
                 AgentStep("agent", "writer", output=answer, tokens=290)]
        return AgentRun(answer=answer, context=None, latency_ms=2400, tokens=670, cost_usd=None, trajectory=steps)
```

An agentic case says what success means, checked deterministically (never by the judge):

```jsonl
{"id": "a-001", "input": "How many orders shipped late in Q3?", "task_type": "agentic", "expected_tools": ["order_db"], "success_criteria": {"answer_matches": "\\b13\\b", "required_tools": ["order_db"], "max_steps": 20}}
```

Then `sagwa run` stores every step, and you get `task.success` plus trajectory metrics (tool-selection accuracy, retry and loop rates, handoff loss, tokens per successful task). `sagwa diff` and `sagwa gate --config config/gates.agentic.yaml` work on them as on any metric. `sagwa rootcause` names why cases failed, the dashboard's **Agent traces** tab shows each trajectory, and `sagwa mcp` lets a coding agent do all of this itself ([docs/MCP.md](docs/MCP.md)).

**On the reference agent** (`examples/agent/`, a multi-agent support bot with four single-change regression variants), cutting the researcher-to-writer handoff to 150 characters took success from 6/8 to 1/8. `agent.handoff_loss_rate` went from 0 to 1.0, `sagwa rootcause` classified all 7 failures as `HANDOFF` with the evidence ("passed on 150 of 344–906 characters"), and the agent gate failed it on tokens per successful task: 31,374 against about 3,900.

## Commands

| Command | Purpose |
|---|---|
| `sagwa run --target T --dataset D` | Run a golden set. `--concurrency N`, `--json out.json`, and `--resume <run_id>` to continue an interrupted run, re-running only missing cases |
| `sagwa diff --baseline A --candidate B` | Per-metric and per-tag comparison: paired bootstrap CI for continuous metrics, exact McNemar's for binary ones, whether each change is better or worse, the cases that flipped, and the tag most affected |
| `sagwa gate --run-id R` | Exit non-zero if a metric misses its threshold. `--baseline A` also fails on a significant regression against run A |
| `sagwa cluster --run-id R` | Group failing cases with HDBSCAN and label each cluster |
| `sagwa rootcause --run-id R --baseline B` | For agent runs: group failing cases by cause (retry loop, lost handoff, wrong tool, skipped step, ...) with the evidence from each trajectory |
| `sagwa improve --target T --dataset D` | For agents with a prompt store: diagnose failures, have an LLM revise one prompt, re-run, and keep the revision only if it's a significant improvement. Asks before applying; `--dry-run` only proposes |
| `sagwa mcp` | Serve these tools over MCP so a coding agent can run, compare, gate and diagnose by itself. See [docs/MCP.md](docs/MCP.md) |
| `sagwa dashboard` | Streamlit trends for metrics, cost and latency, with per-case drill-down |
| `sagwa migrate` | Create or upgrade the database schema |

### Gate config

Thresholds live in version-controlled YAML. Keys are dotted paths into a case's metrics. A metric that is configured but was never computed fails the gate rather than being skipped.

```yaml
metrics:
  safety.pii.flagged:    {op: lte, value: 0.0}
  judge.score:           {op: gte, value: 0.6}
  ragas.faithfulness:    {op: gte, value: 0.85}

# Used only with `sagwa gate --baseline`: fail when the change is
# statistically significant, larger than `tolerance`, and in the bad direction.
regression:
  tolerance: 0.02
```

## Use it in your repo's CI

```yaml
# .github/workflows/eval.yml
on:
  push:
    branches: [main]
  pull_request:

permissions:
  contents: read
  pull-requests: write
  actions: read              # read the baseline from main's run

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: Rajaykumar12/sagwa@main
        with:
          target: my_pkg.adapters:MyAdapter
          dataset: golden_sets/my_set.jsonl
          gates-config: config/gates.yaml
        env:
          GROQ_API_KEY: ${{ secrets.GROQ_API_KEY }}
```

Your repo needs an adapter, a golden set and a gate config. The result is posted as a PR comment and the check fails on a regression.

**Baseline:** a push to your default branch uploads its run database as the `sagwa-baseline` artifact, and each PR gates against it, so the question is "is this PR worse than main?" rather than "does it clear a fixed number?". With no baseline yet, or after GitHub's 90-day artifact expiry, the gate says so and uses absolute thresholds. A workflow that runs the action in more than one job gives each its own `baseline-name`, so the jobs neither overwrite nor gate against each other's baseline. For shared permanent history, point `DATABASE_URL` at Postgres (`pip install -e ".[postgres]"`) and skip the artifacts.

## Cost and runtime

The metrics dominate the cost, not your pipeline. A 50-case RAG run with RAGAS uses about 170K tokens, which is a full day of `gpt-oss-120b`'s free tier (200K/day) and takes around an hour. Two env vars help:

- `SAGWA_RAGAS_METRICS=faithfulness`: one RAGAS metric instead of two. Set it to `""` for none, which brings a 50-case run down to minutes. `context_recall` is off unless listed here (e.g. `faithfulness,context_precision,context_recall`), since it costs another judge call per case.
- `SAGWA_JUDGE_MODEL`, `SAGWA_RAGAS_MODEL`, `SAGWA_CLUSTER_MODEL`: route each role to a different model so each draws on its own rate limit. The judge defaults to `gpt-oss-120b`, the model it was calibrated on; moving it to a smaller model saves quota but gives you an unmeasured judge.

A practical split: a small, fast golden set on every PR, the full set nightly or on merges to main.

## Limitations

- **The judge is not trustworthy enough to gate alone.** The default judge (`v3-naive`: a one-line prompt on `gpt-oss-120b`) agrees with 100 held-out human labels at Cohen's κ 0.66, below the 0.70 target, so `require_calibration()` refuses to let it gate. It replaced a detailed rubric that scored 0.32–0.46; see `calibration/calibration_report.md` §7. Gate on the judge alongside reference metrics and RAGAS, never by itself. `sagwa gate` warns, in its output and the PR comment, whenever it gates on an uncalibrated `judge.score`; `--require-calibrated-judge` turns that warning into a refusal.
- **The regression evidence comes from public benchmarks** (HotpotQA, CNN/DailyMail in `benchmarks/`), not from a product's own traffic.
- **This repo's own CI gates an offline pipeline**: Lead-3 summarization on CNN/DailyMail (`benchmarks/offline.py`), on reference and safety metrics only (`config/gates.ci.yaml`), so it needs no API key. A one-line Lead-3→Lead-1 PR passed every absolute threshold and was blocked by the baseline comparison ([#2](https://github.com/Rajaykumar12/sagwa/pull/2)); a no-op PR passed ([#1](https://github.com/Rajaykumar12/sagwa/pull/1)). CI does not gate an LLM target, because that needs a key and a token budget per PR.
- **Clustering and dashboard are provisional:** `min_cluster_size` is untuned at real scale. The dashboard supports multi-target trend comparison, token trends alongside cost/latency, and gate-config selection in failure clusters; with `v3-naive` the stored judge rationale is usually just the numeric score.
- **Free API tiers limit throughput** to roughly one 50-case RAG run per model per day. `benchmarks/run_benchmarks.sh` deletes its database first.
- **Agent features are newer and less proven than the core.** They are tested, and verified on stored runs of the reference agent: the lossy-handoff variant above, and a thin-planner variant that `rootcause` correctly did *not* blame (its one failure also failed in the baseline). Run live on 2026-11-25: a renamed-tools variant regressed weakly (8/8 → 6/8, root cause TOOL_SELECTION); a no-retry-cap variant didn't loop at all, because the model gives up on a failing tool by itself; and `sagwa improve` ran the full loop and rejected every candidate, since none was a significant improvement on 6–8 cases. Small subsets mean these are mechanism checks, not effect sizes. On a real framework (crewAI #8560, above) the evidence is one known bug on one model; a correctness regression on a real framework is still untested. On the full 41-case golden set the baseline agent scores 34/41 and passes the agent gate profile (`config/gates.agentic.yaml`) on every threshold. Re-graded offline after two grading fixes (a recovered tool error no longer fails `must_not_error`; the not-found pattern no longer accepts an invented "no discount code"), it is still 34/41: `agt-001` now passes and `agt-013` now fails.
- **External tracing is deferred:** Sagwa stores its own agent steps; `results.trace_id` is reserved for a tracer such as Langfuse ([ADR-0010](docs/adr/0010-agent-trace-model.md)).

Storage is SQLite by default; the schema is database-agnostic, so Postgres is a config change.

## License

Apache 2.0. See `LICENSE`.
