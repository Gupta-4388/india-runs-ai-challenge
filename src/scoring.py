"""
Scoring interfaces and an intelligent weighted candidate scorer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from feature_engineering import CandidateFeatures
from jd_parser import JobDescription


@dataclass(frozen=True)
class ScoreResult:
    total: float
    components: dict[str, float]

    @property
    def overall_score(self) -> float:
        return self.total

    @property
    def score_breakdown(self) -> dict[str, float]:
        return self.components


class CandidateScorer(Protocol):
    def score(self, features: CandidateFeatures, job: JobDescription) -> ScoreResult: ...


class IntelligentScorer:
    """
    Intelligent candidate scorer implementing anti-fraud, anti-keyword-stuffing,
    product mindset validation, and multi-factor weighted relevance matching.
    """

    NON_TECH_KEYWORDS = {
        "hr", "recruiter", "marketing", "graphic", "designer", "accountant",
        "sales", "operations", "support", "writer", "social media", "financial",
        "bd", "legal", "teacher", "professor", "civil engineer", "mechanical engineer",
        "project manager", "business analyst"
    }

    TECH_ROLE_KEYWORDS = {
        "software", "developer", "engineer", "programmer", "data scientist",
        "machine learning", "ml", "ai", "tech lead", "cto", "architect"
    }

    ACADEMIC_KEYWORDS = {
        "phd", "postdoc", "post-doc", "research assistant", "professor",
        "lecturer", "academic researcher", "student", "intern"
    }

    PRODUCTION_KEYWORDS = {
        "production", "deploy", "scale", "kubernetes", "docker", "aws", "gcp",
        "pipeline", "service", "system", "real users", "productionized", "ci/cd"
    }

    def score(self, features: CandidateFeatures, job: JobDescription) -> ScoreResult:
        # 1. Technical Relevance (Skills, embeddings, retrieval, vector db, ranking)
        tech_relevance = (
            0.20 * features.skill_match +
            0.20 * features.retrieval_search_experience +
            0.20 * features.embeddings_experience +
            0.20 * features.vector_db_experience +
            0.20 * features.ranking_search_system_experience
        )

        # 2. Experience Fit (Years of experience mapped to JD)
        experience_fit = features.experience_match

        # 3. Company Fit (Product mindset, startup experience, service/consulting penalty)
        company_fit = (
            0.40 * features.product_company_experience +
            0.40 * features.startup_experience +
            0.20 * (1.0 - features.consulting_penalty)
        )

        # 4. Behavioral & Availability (Signals, active, open to work, notice period)
        behavioral_and_availability = (
            0.40 * features.availability_score +
            0.30 * features.recruiter_activity_score +
            0.20 * features.behavioral_signal_score +
            0.10 * features.notice_period_score
        )

        # 5. Location & Career Growth
        location_and_growth = (
            0.50 * features.location_score +
            0.50 * features.career_growth_score
        )

        # Calculate raw weighted score
        raw_score = (
            0.35 * tech_relevance +
            0.15 * experience_fit +
            0.20 * company_fit +
            0.20 * behavioral_and_availability +
            0.10 * location_and_growth
        )

        # 6. Apply Penalties
        penalty_multiplier = 1.0

        # A. Keyword Stuffing Filter (Non-technical title trying to stuff AI keywords)
        title_lower = features.current_title.lower()
        is_non_tech = any(keyword in title_lower for keyword in self.NON_TECH_KEYWORDS)
        is_tech = any(keyword in title_lower for keyword in self.TECH_ROLE_KEYWORDS)
        
        # If they have a non-tech title and lack tech role keywords, they are non-technical
        if is_non_tech and not is_tech:
            # Severe penalty for non-tech keyword stuffers to keep them out of the top 100
            penalty_multiplier *= 0.01

        # B. Pure Research Filter (Academic keywords without industry/production keywords in profile/history)
        search_text_lower = features.searchable_text.lower()
        has_academic = any(k in search_text_lower for k in self.ACADEMIC_KEYWORDS)
        has_production = any(k in search_text_lower for k in self.PRODUCTION_KEYWORDS)
        if has_academic and not has_production:
            penalty_multiplier *= 0.65

        # C. Honeypot/Suspicious Profile Filter
        # Strict hard filter: if honeypot risk is above threshold, drop score to 0.0
        if features.honeypot_risk_score > 0.15:
            penalty_multiplier = 0.0

        # D. Inconsistency Penalty
        if features.career_consistency_score < 0.75:
            # Scale down proportionally for messy/erratic histories
            penalty_multiplier *= (features.career_consistency_score / 0.75)

        # Final score calculation
        final_score = raw_score * penalty_multiplier

        components = {
            "tech_relevance": round(tech_relevance, 4),
            "experience_fit": round(experience_fit, 4),
            "company_fit": round(company_fit, 4),
            "behavioral_and_availability": round(behavioral_and_availability, 4),
            "location_and_growth": round(location_and_growth, 4),
            "raw_score": round(raw_score, 4),
            "penalty_multiplier": round(penalty_multiplier, 4),
            "final_score": round(final_score, 8)
        }

        return ScoreResult(total=round(final_score, 8), components=components)


class BaselineScorer(IntelligentScorer):
    """
    Wrapper for backward compatibility, routing all baseline score calls to the
    IntelligentScorer logic to ensure standard ranking script uses the advanced engine.
    """
    pass
