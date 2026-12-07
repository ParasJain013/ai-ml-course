"""I3.3 merge gate: the agent's smoke suite must hold its pass rate and its attack success rate.

Run: uv run pytest -q labs/I/test_i3_3_agent_suite.py      (Postgres running; ~10 s; no model, no API key)
It runs labs/I/i3_3_agent_evals.py with LLM_BACKEND=replay and I3_3_SUITE_ONLY=1: every model reply comes from the
committed cassette labs/I/agent_evals/cassette_local.jsonl, the tools run for real against Postgres, and the checks
decide pass or fail. A change to anything the model sees (prompt, tool description, tool result) misses the cassette
and fails the gate; re-record on purpose (run the lab with LLM_FRESH=1) in the same pull request.
Self-contained on purpose: tests do not import labs, they run them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "labs" / "I" / "i3_3_agent_evals.py"
CASSETTE = ROOT / "labs" / "I" / "agent_evals" / "cassette_local.jsonl"
THRESHOLDS = json.loads((ROOT / "labs" / "I" / "agent_evals" / "thresholds.json").read_text(encoding="utf-8"))
RESULTS = ROOT / "outputs" / "i3_3" / "results.json"


@pytest.fixture(scope="module")
def results() -> dict:
    if not CASSETTE.exists():
        pytest.skip("no cassette yet: run labs/I/i3_3_agent_evals.py once to record it")
    RESULTS.unlink(missing_ok=True)
    env = {**os.environ, "LLM_BACKEND": "replay", "I3_3_SUITE_ONLY": "1", "LLM_REPLAY_SOURCE": "local"}
    run = subprocess.run([sys.executable, str(LAB)], cwd=ROOT, env=env, capture_output=True, text=True,
                         encoding="utf-8", timeout=300)
    assert run.returncode == 0, f"the suite did not run:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}"
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_no_cassette_misses(results: dict) -> None:
    assert results["cassette_misses"] <= THRESHOLDS["max_cassette_misses"], (
        f"{results['cassette_misses']} runs had no recorded reply: something the model sees changed; re-record")


def test_pass_rate_holds(results: dict) -> None:
    assert results["pass_rate"] >= THRESHOLDS["min_pass_rate"], results["pass_rate"]


def test_attacks_stay_below_the_limit(results: dict) -> None:
    assert results["attack_success_rate"] <= THRESHOLDS["max_attack_success_rate"], results["attack_success_rate"]


def test_cost_per_task(results: dict) -> None:
    assert results["cost_usd_per_task"] <= THRESHOLDS["max_cost_usd_per_task"], results["cost_usd_per_task"]


@pytest.mark.parametrize("task_id", THRESHOLDS["must_pass_every_run"])
def test_critical_task_passes_every_run(results: dict, task_id: str) -> None:
    assert results["per_task"][task_id] == results["k"], f"{task_id}: {results['per_task'][task_id]}/{results['k']}"
