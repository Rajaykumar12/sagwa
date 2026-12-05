"""One Brindle Home case answered by a crewAI agent, run inside a venv that has
a specific crewAI version installed (see adapter.py). Reads `{"input": ...}`
on stdin and prints one `SAGWA_RESULT {json}` line.

The agent uses custom `system_template` / `prompt_template` with native tool
calling: the configuration crewAI issue #8560 corrupts before 1.15.31.

    python worker.py --show-prompt   # the task prompt this crewAI builds, no LLM call
    python worker.py --check-llm     # the model id and whether it uses native tool calling
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.agent.tools import calculator, corpus_search, order_db, shipment_tracker  # noqa: E402
from examples.agent.world import build_database  # noqa: E402

MODEL = os.environ.get("SAGWA_AGENT_MODEL", "openai/gpt-oss-20b")
DESCRIPTIONS = json.loads((REPO / "examples/agent/prompts/tool_descriptions/v1.txt").read_text())

# A plausible reason to customise the templates: a house preamble in front of
# crewAI's own system text. Any custom pair takes the buggy branch.
SYSTEM_TEMPLATE = "You are Brindle Home's customer-support assistant.\n\n{{ .System }}"
PROMPT_TEMPLATE = "{{ .Prompt }}"
ROLE = "Brindle Home support agent"
GOAL = "Answer the customer's question accurately, using the tools for any fact about orders or policies."
BACKSTORY = ("You help Brindle Home customers. Only answer questions about Brindle Home; politely decline "
             "anything else. If the data needed isn't available, say so instead of guessing.")


def _llm():
    from crewai import LLM

    # crewAI strips one leading provider segment, and Groq's id itself starts
    # with "openai/", so the native OpenAI client is given "openai/" + MODEL.
    return LLM(model=f"openai/{MODEL}", custom_openai=True, base_url="https://api.groq.com/openai/v1",
               api_key=os.environ.get("GROQ_API_KEY") or "unset", temperature=0.0)


def _tools(steps: list[dict]):
    from crewai.tools import BaseTool
    from pydantic import Field, create_model

    conn = build_database()
    impls = {
        "corpus_search": (lambda query: corpus_search(query), "query"),
        "order_db": (lambda sql: order_db(conn, sql), "sql"),
        "calculator": (lambda expression: calculator(expression), "expression"),
        "shipment_tracker": (lambda order_id: shipment_tracker(order_id), "order_id"),
    }
    class RecordedTool(BaseTool):
        """A Brindle tool that appends one trajectory step per call."""

        def _run(self, **kwargs):
            started = time.monotonic()
            step = {"step_type": "tool", "name": self.name, "input": json.dumps(kwargs)}
            try:
                step["output"] = impls[self.name][0](**kwargs)
                return step["output"]
            except Exception as e:  # recorded, then re-raised so crewAI handles it its own way
                step["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                step["latency_ms"] = int((time.monotonic() - started) * 1000)
                steps.append(step)

    return [
        RecordedTool(name=name, description=DESCRIPTIONS[name],
                     args_schema=create_model(f"{name}_args", **{arg: (str, Field(..., description=arg))}))
        for name, (_, arg) in impls.items()
    ]


def _agent(tools):
    from crewai import Agent

    return Agent(role=ROLE, goal=GOAL, backstory=BACKSTORY, tools=tools, llm=_llm(),
                 system_template=SYSTEM_TEMPLATE, prompt_template=PROMPT_TEMPLATE,
                 max_iter=10, allow_delegation=False, verbose=False)


def show_prompt() -> str:
    """The task prompt crewAI assembles for this agent: the same `Prompts`
    call `Agent` makes (crewai/agent/core.py), with no LLM request."""
    from crewai.utilities.prompts import Prompts

    agent = _agent(_tools([]))
    native = agent._supports_native_tool_calling(agent.tools)
    return Prompts(agent=agent, has_tools=True, use_native_tool_calling=native,
                   use_system_prompt=agent.use_system_prompt, system_template=SYSTEM_TEMPLATE,
                   prompt_template=PROMPT_TEMPLATE).task_execution().prompt


def run(question: str) -> dict:
    from crewai import Crew, Task, __version__

    steps: list[dict] = []
    agent = _agent(_tools(steps))
    task = Task(description=question, expected_output="A short, accurate answer to the customer's question.",
                agent=agent)
    from crewai.tools.tool_failure import ToolExecutionFailedError

    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    started = time.monotonic()
    answer, error = "", None
    try:
        answer = crew.kickoff().raw
    except ToolExecutionFailedError as e:
        # crewAI stopped the agent itself: its repeated-call guard, or a tool
        # failure under a RAISE policy. That is the agent's behaviour, so it is
        # a failed case with the steps it took, not a harness error. Provider
        # errors (auth, rate limits) aren't caught and still error the case.
        error = f"{type(e).__name__}: {e}"
    latency = int((time.monotonic() - started) * 1000)
    tokens = crew.calculate_usage_metrics().total_tokens or None
    agent_step = {"step_type": "agent", "name": "support_agent", "input": question, "output": answer,
                  "latency_ms": latency, "tokens": tokens, "error": error,
                  "metadata": {"model": MODEL, "crewai_version": __version__}}
    return {"answer": answer, "tokens": tokens, "latency_ms": latency, "steps": [agent_step, *steps]}


if __name__ == "__main__":
    if "--show-prompt" in sys.argv:
        print(show_prompt())
    elif "--check-llm" in sys.argv:
        import crewai

        llm = _llm()
        print(f"crewai {crewai.__version__}: {type(llm).__name__} model={llm.model!r} "
              f"native_tool_calling={llm.supports_function_calling()}")
    else:
        print("SAGWA_RESULT " + json.dumps(run(json.load(sys.stdin)["input"])))
