"""Smoke-test the classifier evaluation harness."""

from __future__ import annotations

import asyncio
from pathlib import Path

from scripts.evaluate_classifier import evaluate


def test_bundled_smoke_fixture_runs_and_reports_both_error_classes() -> None:
    dataset = Path("evaluation/backchannel_smoke.json")
    result = asyncio.run(evaluate(dataset))
    assert result.total == 20
    assert result.backchannel_count == 10
    assert result.command_count == 10
    assert 0.0 <= result.false_interruption_rate <= 1.0
    assert 0.0 <= result.missed_command_rate <= 1.0
