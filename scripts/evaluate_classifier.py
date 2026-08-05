"""Evaluate a Gatekeeper classifier against a labeled JSON fixture.

The bundled data is a smoke fixture for the harness, not a representative
accuracy benchmark. Replace it with a reviewed dataset before making resume or
README accuracy claims.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from acoustic_gatekeeper.classification.base import BargeInDecision
from acoustic_gatekeeper.classification.lexical import LexicalBackchannelClassifier


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    dataset: str
    classifier: str
    total: int
    correct: int
    accuracy: float
    backchannel_count: int
    false_interruptions: int
    false_interruption_rate: float
    command_count: int
    missed_commands: int
    missed_command_rate: float
    latency_p50_ms: float
    latency_p95_ms: float


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * percentile)))
    return ordered[index]


async def evaluate(dataset_path: Path) -> EvaluationResult:
    raw = await asyncio.to_thread(dataset_path.read_text, encoding="utf-8")
    payload = json.loads(raw)
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset must contain a non-empty 'cases' list")

    classifier = LexicalBackchannelClassifier()
    correct = 0
    backchannel_count = 0
    false_interruptions = 0
    command_count = 0
    missed_commands = 0
    latencies: list[float] = []

    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"case {index} must be an object")
        text = str(case.get("text", ""))
        try:
            expected = BargeInDecision(str(case["label"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"case {index} has an invalid label") from exc

        started = time.perf_counter_ns()
        predicted = await classifier.classify(text)
        latencies.append((time.perf_counter_ns() - started) / 1_000_000)

        correct += predicted is expected
        if expected is BargeInDecision.BACKCHANNEL:
            backchannel_count += 1
            false_interruptions += predicted is BargeInDecision.COMMAND
        elif expected is BargeInDecision.COMMAND:
            command_count += 1
            missed_commands += predicted is not BargeInDecision.COMMAND

    total = len(cases)
    return EvaluationResult(
        dataset=str(dataset_path),
        classifier=type(classifier).__name__,
        total=total,
        correct=correct,
        accuracy=correct / total,
        backchannel_count=backchannel_count,
        false_interruptions=false_interruptions,
        false_interruption_rate=(
            false_interruptions / backchannel_count if backchannel_count else 0.0
        ),
        command_count=command_count,
        missed_commands=missed_commands,
        missed_command_rate=missed_commands / command_count if command_count else 0.0,
        latency_p50_ms=statistics.median(latencies),
        latency_p95_ms=_percentile(latencies, 0.95),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/backchannel_smoke.json"),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(evaluate(args.dataset))
    rendered = json.dumps(asdict(result), indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{rendered}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
