"""
Submission Generator for the Intelligent Candidate Discovery System.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from data_loader import CandidateLoader
from feature_engineering import FeatureEngineer
from jd_parser import JobDescriptionParser
from ranking import CandidateRanker
from reasoning import ReasoningGenerator
from scoring import IntelligentScorer
from validation_runner import ValidationRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class SubmissionGenerator:
    """
    Orchestrator class to run the candidate ranking and compile the submission CSV.
    """
    def __init__(self, candidates_path: Path, jd_path: Path, output_path: Path):
        self.candidates_path = candidates_path
        self.jd_path = jd_path
        self.output_path = output_path

    def run_pipeline(self) -> bool:
        """
        Executes the entire ranking and submission workflow:
        - Parses job requirements
        - Loads and scores candidates
        - Selects and ranks top 100
        - Generates explanations
        - Writes CSV output
        - Runs validation checks
        
        Returns:
            bool: True if pipeline succeeds and validation passes, False otherwise.
        """
        logger.info(f"Parsing job description from: {self.jd_path}")
        parser = JobDescriptionParser()
        job = parser.parse(self.jd_path)
        logger.info(f"Parsed job requirements: '{job.title}'")

        logger.info("Initializing feature engineer and intelligent scorer...")
        engineer = FeatureEngineer(job)
        scorer = IntelligentScorer()
        ranker = CandidateRanker(job, engineer, scorer)

        logger.info(f"Loading candidates from: {self.candidates_path}")
        # Initialize streaming loader
        loader = CandidateLoader(self.candidates_path, validate=True, on_error="skip")
        
        # Stream candidates and rank top 100
        logger.info("Streaming and ranking candidates (selecting top 100)...")
        ranked_candidates = ranker.rank(loader.iter_candidates(), top_k=100)
        logger.info(f"Ranking complete. Found {len(ranked_candidates)} candidates.")

        if not ranked_candidates:
            logger.error("No valid candidates were ranked.")
            return False

        # Generate reasoning and compile CSV data
        logger.info("Generating grounded explainability reasoning for top 100 candidates...")
        reasoning_gen = ReasoningGenerator()
        
        rows = []
        for ranked in ranked_candidates:
            reasoning = reasoning_gen.generate(ranked)
            # Clean up newlines for safe CSV layout
            reasoning = reasoning.replace("\n", " ").replace("\r", " ").strip()
            
            rows.append({
                "candidate_id": ranked.features.candidate_id,
                "rank": ranked.rank,
                "score": f"{ranked.score.total:.8f}",
                "reasoning": reasoning
            })

        # Save to output CSV
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Writing final submission CSV to: {self.output_path}")
        
        headers = ["candidate_id", "rank", "score", "reasoning"]
        try:
            with self.output_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
            logger.info("Submission CSV written successfully.")
        except Exception as exc:
            logger.error(f"Failed to write submission CSV: {exc}")
            return False

        # Trigger Validation
        logger.info("Triggering validation checker...")
        validator = ValidationRunner(self.output_path)
        errors = validator.validate()
        
        if errors:
            logger.error("Submission format validation FAILED with the following errors:")
            for err in errors:
                logger.error(f"- {err}")
            return False
        
        logger.info("Submission format validation PASSED. File is ready for submission!")
        return True


if __name__ == "__main__":
    import sys
    WORKSPACE_DIR = Path(__file__).resolve().parent.parent
    
    candidates_file = WORKSPACE_DIR / "candidates.jsonl"
    jd_file = WORKSPACE_DIR / "job_description.docx"
    output_file = WORKSPACE_DIR / "output" / "submission.csv"

    generator = SubmissionGenerator(candidates_file, jd_file, output_file)
    success = generator.run_pipeline()
    sys.exit(0 if success else 1)
