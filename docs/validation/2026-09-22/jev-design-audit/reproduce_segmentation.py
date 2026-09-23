"""Reproduce the audited segmentation boundary defect without a provider."""

from __future__ import annotations

import asyncio
import json

from mnemos.config import JudgmentConfig
from mnemos.extraction.judged_classification import _segment
from mnemos.extraction.source_selection import source_units
from mnemos.judgment import JudgmentTrace, MockJudge
from mnemos.types import EpisodicEvent


async def main() -> None:
    observations = []
    for count in (39, 40, 41, 80, 81):
        content = "\n".join(f"Clause {index}" for index in range(count))
        event = EpisodicEvent(
            event_fingerprint=f"segmentation-audit-{count}",
            role="user",
            content=content,
            normalized_content=content,
        )
        trace = JudgmentTrace()
        ranges = await _segment(
            event,
            source_units(content),
            MockJudge({"continues:*": 1.0}),
            JudgmentConfig(),
            trace,
        )
        observations.append(
            {
                "unit_count": count,
                "expected_ranges": [[0, count - 1]],
                "observed_ranges": ranges,
                "expected_questions": count - 1,
                "observed_questions": sum(call["question_count"] for call in trace.calls),
            }
        )
    print(json.dumps(observations, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
