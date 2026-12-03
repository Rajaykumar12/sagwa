"""Sagwa adapters for one crewAI agent, pinned to two crewAI releases: 1.15.30
has issue #8560 (custom templates get the text-mode tool-use slice and the task
twice), 1.15.31 ships its fix (PR #8561). Same agent, tools, model and golden
set; only the crewAI version differs.

Each case runs `worker.py` in that version's own venv, so crewAI's pinned
dependencies never meet Sagwa's. Venvs live in `$SAGWA_CREWAI_VENVS`
(default `~/venvs`), as `crewai-<version>`:

    uv venv --python 3.12 ~/venvs/crewai-1.15.30
    VIRTUAL_ENV=~/venvs/crewai-1.15.30 uv pip install crewai==1.15.30

    sagwa run --target examples.crewai_agent.adapter:CrewAI_1_15_30 \\
      --dataset golden_sets/agentic_sandbox.jsonl --concurrency 1
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from sagwa.adapters.base import AgentRun, AgentStep

WORKER = Path(__file__).with_name("worker.py")
TIMEOUT_S = 300


class _CrewAIAgent:
    crewai_version: str

    def __init__(self):
        venvs = Path(os.environ.get("SAGWA_CREWAI_VENVS", Path.home() / "venvs")).expanduser()
        self.python = venvs / f"crewai-{self.crewai_version}" / "bin" / "python"
        if not self.python.exists():
            raise FileNotFoundError(f"no crewAI {self.crewai_version} venv at {self.python.parent.parent}")
        self.model_label = os.environ.get("SAGWA_AGENT_MODEL", "openai/gpt-oss-20b")
        self.prompt_versions = {"crewai": self.crewai_version}  # recorded as Run.prompt_version
        descriptions = json.loads(WORKER.parent.parent.joinpath("agent/prompts/tool_descriptions/v1.txt").read_text())
        self.target_config = {"framework": f"crewai=={self.crewai_version}", "tools": descriptions}

    def run(self, case_input: str) -> AgentRun:
        proc = subprocess.run([str(self.python), str(WORKER)], input=json.dumps({"input": case_input}),
                              capture_output=True, text=True, timeout=TIMEOUT_S)
        line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("SAGWA_RESULT ")), None)
        if proc.returncode != 0 or line is None:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
            raise RuntimeError(f"crewAI {self.crewai_version} worker failed (exit {proc.returncode}): "
                               + " | ".join(tail))
        out = json.loads(line.removeprefix("SAGWA_RESULT "))
        return AgentRun(answer=out["answer"], context=None, latency_ms=out["latency_ms"], tokens=out["tokens"],
                        cost_usd=None, trajectory=[AgentStep(**s) for s in out["steps"]])


class CrewAI_1_15_30(_CrewAIAgent):
    """crewAI with issue #8560: the buggy prompt assembly."""

    name = "crewai-1.15.30"
    crewai_version = "1.15.30"


class CrewAI_1_15_31(_CrewAIAgent):
    """crewAI with the fix (PR #8561)."""

    name = "crewai-1.15.31"
    crewai_version = "1.15.31"
