"""Command-line entry point for the candidate ranking pipeline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from data_loader import CandidateLoader
from feature_engineering import FeatureEngineer
from jd_parser import JobDescriptionParser
from ranking import CandidateRanker
from reasoning import ReasoningGenerator
from scoring import BaselineScorer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank candidates for a job description")
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--job-description", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="Read only N candidates (development only)")
    return parser


def run(args: argparse.Namespace) -> None:
    job = JobDescriptionParser().parse(args.job_description)
    loader = CandidateLoader(args.candidates)
    engineer = FeatureEngineer(job)
    ranker = CandidateRanker(job, engineer, BaselineScorer())
    ranked = ranker.rank(loader.iter_candidates(limit=args.limit), top_k=args.top_k)
    reasoning = ReasoningGenerator()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for item in ranked:
            writer.writerow(
                [
                    item.features.candidate_id,
                    item.rank,
                    f"{item.score.total:.8f}",
                    reasoning.generate(item),
                ]
            )


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
