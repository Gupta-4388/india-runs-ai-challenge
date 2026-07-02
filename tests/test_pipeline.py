"""
Unit and Integration Tests for the Candidate Discovery Backend and Pipeline.
"""

import sys
import unittest
from pathlib import Path

# Add directories to system path
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(WORKSPACE_DIR / "src"))
sys.path.append(str(WORKSPACE_DIR / "backend"))

from app import DocumentReader, SignalsDocParser, CandidateReader
from feature_engineering import FeatureEngineer, CandidateFeatures
from jd_parser import JobDescriptionParser
from scoring import IntelligentScorer, ScoreResult
from ranking import RankedCandidate
from reasoning import ReasoningGenerator

class TestDocumentReader(unittest.TestCase):
    def setUp(self):
        self.jd_path = WORKSPACE_DIR / "job_description.docx"
        self.signals_path = WORKSPACE_DIR / "redrob_signals_doc.docx"

    def test_read_text_jd(self):
        """Verify that text can be read from job_description.docx."""
        self.assertTrue(self.jd_path.is_file(), "job_description.docx must exist")
        text = DocumentReader.read_text(self.jd_path)
        self.assertIn("Senior AI Engineer", text)
        self.assertIn("Redrob", text)

    def test_read_text_signals(self):
        """Verify that text can be read from redrob_signals_doc.docx."""
        self.assertTrue(self.signals_path.is_file(), "redrob_signals_doc.docx must exist")
        text = DocumentReader.read_text(self.signals_path)
        self.assertIn("Behavioral Signals", text)

    def test_read_tables_signals(self):
        """Verify that tables are parsed from redrob_signals_doc.docx."""
        self.assertTrue(self.signals_path.is_file())
        tables = DocumentReader.read_tables(self.signals_path)
        self.assertGreater(len(tables), 0, "There should be at least one table in signals doc")
        
        # Verify the structure of the first table
        first_table = tables[0]
        self.assertGreater(len(first_table), 5, "Signals table should have multiple rows")
        
        # Verify columns in the first row (headers)
        headers = [col.lower() for col in first_table[0]]
        self.assertTrue(
            any("signal" in h or "measure" in h for h in headers),
            f"Table headers should contain 'signal' or 'measure', got {headers}"
        )


class TestSignalsDocParser(unittest.TestCase):
    def setUp(self):
        self.signals_path = WORKSPACE_DIR / "redrob_signals_doc.docx"

    def test_parse_signals(self):
        """Verify that redrob_signals_doc.docx is parsed into structured list of 23 signals."""
        parser = SignalsDocParser(self.signals_path)
        signals = parser.get_structured_signals()
        
        # There are 23 signals described in the document
        self.assertEqual(len(signals), 23, f"Should parse exactly 23 signals, found {len(signals)}")
        
        # Verify fields in the first signal
        first_signal = signals[0]
        self.assertEqual(first_signal["name"], "profile_completeness_score")
        self.assertEqual(first_signal["range"], "0-100")
        self.assertIn("How much of the profile", first_signal["description"])


class TestCandidateReader(unittest.TestCase):
    def setUp(self):
        self.candidates_path = WORKSPACE_DIR / "sample_candidates.json"

    def test_stream_candidates(self):
        """Verify streaming loader retrieves candidate dicts from sample json."""
        self.assertTrue(self.candidates_path.is_file(), "sample_candidates.json must exist")
        reader = CandidateReader(self.candidates_path)
        
        candidates = list(reader.stream_candidates(limit=5, offset=0))
        self.assertEqual(len(candidates), 5)
        
        # Verify structure of first candidate
        candidate = candidates[0]
        self.assertIn("candidate_id", candidate)
        self.assertIn("profile", candidate)
        self.assertIn("redrob_signals", candidate)


class TestFeatureEngineering(unittest.TestCase):
    def setUp(self):
        jd_path = WORKSPACE_DIR / "job_description.docx"
        self.assertTrue(jd_path.is_file())
        self.job = JobDescriptionParser().parse(jd_path)
        self.engineer = FeatureEngineer(self.job)
        self.candidates_path = WORKSPACE_DIR / "sample_candidates.json"

    def test_feature_extraction(self):
        """Ensure all 19 features are calculated and bounded in [0, 1]."""
        reader = CandidateReader(self.candidates_path)
        candidates = list(reader.stream_candidates(limit=10))
        
        for candidate in candidates:
            features = self.engineer.transform(candidate)
            self.assertIsInstance(features, CandidateFeatures)
            
            # Check model features dictionary
            model_feats = features.model_features()
            self.assertEqual(len(model_feats), 19, f"Should have exactly 19 features, got {len(model_feats)}")
            
            # Check bounds of every feature
            for name, val in model_feats.items():
                self.assertTrue(
                    0.0 <= val <= 1.0,
                    f"Feature {name} is out of bounds [0, 1] with value {val}"
                )


class TestCandidateScorer(unittest.TestCase):
    def setUp(self):
        jd_path = WORKSPACE_DIR / "job_description.docx"
        self.job = JobDescriptionParser().parse(jd_path)
        self.scorer = IntelligentScorer()

    def test_overall_score_structure(self):
        """Verify ScoreResult provides overall_score and score_breakdown property aliases."""
        dummy_features = CandidateFeatures(
            candidate_id="123", current_title="Senior AI Engineer", location="Noida", country="India",
            years_experience=6.0, skill_names=frozenset(["python", "embeddings"]), searchable_text="python embeddings",
            current_company="Company A", current_industry="Tech", career_count=2, open_to_work=True,
            recruiter_response_rate=0.9, notice_period_days=30, preferred_work_mode="hybrid", willing_to_relocate=True,
            days_since_active=5, skill_match=0.8, experience_match=1.0, retrieval_search_experience=0.7,
            embeddings_experience=0.8, vector_db_experience=0.6, ranking_search_system_experience=0.5,
            product_company_experience=0.8, startup_experience=0.7, consulting_penalty=0.0,
            behavioral_signal_score=0.9, recruiter_activity_score=0.85, availability_score=0.9,
            career_growth_score=0.8, career_consistency_score=0.95, education_score=0.8,
            certification_score=0.5, location_score=1.0, notice_period_score=0.83, honeypot_risk_score=0.0
        )
        
        result = self.scorer.score(dummy_features, self.job)
        self.assertIsInstance(result, ScoreResult)
        self.assertEqual(result.total, result.overall_score)
        self.assertEqual(result.components, result.score_breakdown)

    def test_honeypot_risk_zeroing(self):
        """Verify that high honeypot risk results in a score of zero."""
        suspicious_features = CandidateFeatures(
            candidate_id="123", current_title="Senior AI Engineer", location="Noida", country="India",
            years_experience=6.0, skill_names=frozenset(["python"]), searchable_text="python",
            current_company="Company A", current_industry="Tech", career_count=2, open_to_work=True,
            recruiter_response_rate=0.9, notice_period_days=30, preferred_work_mode="hybrid", willing_to_relocate=True,
            days_since_active=5, skill_match=0.8, experience_match=1.0, retrieval_search_experience=0.7,
            embeddings_experience=0.8, vector_db_experience=0.6, ranking_search_system_experience=0.5,
            product_company_experience=0.8, startup_experience=0.7, consulting_penalty=0.0,
            behavioral_signal_score=0.9, recruiter_activity_score=0.85, availability_score=0.9,
            career_growth_score=0.8, career_consistency_score=0.95, education_score=0.8,
            certification_score=0.5, location_score=1.0, notice_period_score=0.83, honeypot_risk_score=0.25 # high risk!
        )
        result = self.scorer.score(suspicious_features, self.job)
        self.assertEqual(result.overall_score, 0.0)


class TestReasoningGenerator(unittest.TestCase):
    def setUp(self):
        self.generator = ReasoningGenerator()
        self.dummy_features = CandidateFeatures(
            candidate_id="CAND_0000001", current_title="Senior AI Engineer", location="Pune", country="India",
            years_experience=7.5, skill_names=frozenset(["python", "embeddings", "milvus"]),
            searchable_text="python embeddings milvus", current_company="TechCorp", current_industry="Software",
            career_count=3, open_to_work=True, recruiter_response_rate=0.95, notice_period_days=30,
            preferred_work_mode="remote", willing_to_relocate=True, days_since_active=3,
            skill_match=0.9, experience_match=1.0, retrieval_search_experience=0.8,
            embeddings_experience=0.9, vector_db_experience=0.8, ranking_search_system_experience=0.7,
            product_company_experience=0.9, startup_experience=0.8, consulting_penalty=0.0,
            behavioral_signal_score=0.95, recruiter_activity_score=0.9, availability_score=0.95,
            career_growth_score=0.85, career_consistency_score=0.9, education_score=0.8,
            certification_score=0.0, location_score=1.0, notice_period_score=0.83, honeypot_risk_score=0.0
        )
        self.dummy_candidate = {
            "candidate_id": "CAND_0000001",
            "profile": {"current_title": "Senior AI Engineer", "current_company": "TechCorp", "years_of_experience": 7.5},
            "skills": [{"name": "python"}, {"name": "embeddings"}, {"name": "milvus"}],
            "education": [{"degree": "B.Tech Computer Science", "school": "IIT Bombay"}],
            "redrob_signals": {"recruiter_response_rate": 0.95, "profile_completeness_score": 90}
        }
        self.dummy_score = ScoreResult(total=0.885, components={})
        self.ranked = RankedCandidate(
            rank=1, candidate=self.dummy_candidate, features=self.dummy_features, score=self.dummy_score
        )

    def test_explanation_sections(self):
        """Verify that explanation generated has all 6 requested fields and is grounded."""
        explanation = self.generator.generate(self.ranked)
        
        # Check required labels
        self.assertIn("Overall Score:", explanation)
        self.assertIn("Strengths:", explanation)
        self.assertIn("Weaknesses:", explanation)
        self.assertIn("Behavioral Highlights:", explanation)
        self.assertIn("Evidence Used:", explanation)
        self.assertIn("Ranking Justification:", explanation)
        
        # Verify grounded facts
        self.assertIn("0.8850", explanation) # score
        self.assertIn("7.5 years of experience", explanation)
        self.assertIn("TechCorp", explanation)
        self.assertIn("IIT Bombay", explanation)
        self.assertIn("actively open to new roles", explanation)


if __name__ == "__main__":
    unittest.main()
