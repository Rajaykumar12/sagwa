"""The crewAI adapter's process boundary, with a fake venv python standing in
for crewAI so the test needs neither crewAI nor an API key."""
import json
import stat

import pytest

from examples.crewai_agent.adapter import CrewAI_1_15_30


def _fake_venv(tmp_path, script: str):
    python = tmp_path / "crewai-1.15.30" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\ncat > /dev/null\n" + script)
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def test_worker_output_becomes_an_agent_run(tmp_path, monkeypatch):
    result = {"answer": "13", "tokens": 900, "latency_ms": 1200, "steps": [
        {"step_type": "agent", "name": "support_agent", "tokens": 900, "metadata": {"crewai_version": "1.15.30"}},
        {"step_type": "tool", "name": "order_db", "input": "{}", "output": "13", "latency_ms": 3},
        {"step_type": "tool", "name": "calculator", "input": "{}", "error": "SyntaxError: bad", "latency_ms": 1},
    ]}
    venvs = _fake_venv(tmp_path, f"echo 'crewai noise'\necho 'SAGWA_RESULT {json.dumps(result)}'\n")
    monkeypatch.setenv("SAGWA_CREWAI_VENVS", str(venvs))

    adapter = CrewAI_1_15_30()
    run = adapter.run("How many orders shipped late?")
    assert run.answer == "13" and run.tokens == 900 and run.step_count == 3
    assert [s.name for s in run.trajectory if s.step_type == "tool"] == ["order_db", "calculator"]
    assert run.trajectory[2].error == "SyntaxError: bad"
    assert adapter.prompt_versions == {"crewai": "1.15.30"}
    assert adapter.target_config["framework"] == "crewai==1.15.30"


def test_a_failed_worker_raises_with_its_stderr(tmp_path, monkeypatch):
    venvs = _fake_venv(tmp_path, "echo 'openai.AuthenticationError: 401' >&2\nexit 1\n")
    monkeypatch.setenv("SAGWA_CREWAI_VENVS", str(venvs))
    with pytest.raises(RuntimeError, match="exit 1.*AuthenticationError"):
        CrewAI_1_15_30().run("q")


def test_a_missing_venv_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv("SAGWA_CREWAI_VENVS", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="crewAI 1.15.30"):
        CrewAI_1_15_30()
