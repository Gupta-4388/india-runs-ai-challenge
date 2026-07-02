"""Memory-efficient, deterministic candidate ranking."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from feature_engineering import FeatureEngineer, CandidateFeatures
from jd_parser import JobDescription
from scoring import CandidateScorer, ScoreResult


@dataclass(frozen=True)
class RankedCandidate:
    rank: int
    candidate: Mapping[str, Any]
    features: CandidateFeatures
    score: ScoreResult


class CandidateRanker:
    def __init__(
        self,
        job: JobDescription,
        feature_engineer: FeatureEngineer,
        scorer: CandidateScorer,
    ) -> None:
        self.job = job
        self.feature_engineer = feature_engineer
        self.scorer = scorer

    def rank(
        self, candidates: Iterable[Mapping[str, Any]], *, top_k: int = 100
    ) -> list[RankedCandidate]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        heap: list[tuple[float, int, int, Mapping[str, Any], CandidateFeatures, ScoreResult]] = []
        for sequence, candidate in enumerate(candidates):
            features = self.feature_engineer.transform(candidate)
            score = self.scorer.score(features, self.job)
            numeric_id = self._numeric_candidate_id(features.candidate_id)
            item = (score.total, -numeric_id, sequence, candidate, features, score)
            if len(heap) < top_k:
                heapq.heappush(heap, item)
            elif item[:2] > heap[0][:2]:
                heapq.heapreplace(heap, item)

        ordered = sorted(heap, key=lambda item: (-item[0], item[4].candidate_id))
        return [
            RankedCandidate(rank=index, candidate=item[3], features=item[4], score=item[5])
            for index, item in enumerate(ordered, start=1)
        ]

    @staticmethod
    def _numeric_candidate_id(candidate_id: str) -> int:
        try:
            return int(candidate_id.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return 10**12
