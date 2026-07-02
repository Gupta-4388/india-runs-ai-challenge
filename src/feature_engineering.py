"""
Explainable, normalized feature extraction for candidate ranking.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Iterable, Iterator, Mapping

from jd_parser import JobDescription


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True, slots=True)
class CandidateFeatures:
    candidate_id: str
    current_title: str
    location: str
    country: str
    years_experience: float
    skill_names: frozenset[str]
    searchable_text: str
    current_company: str
    current_industry: str
    career_count: int
    open_to_work: bool
    recruiter_response_rate: float
    notice_period_days: int
    preferred_work_mode: str
    willing_to_relocate: bool
    days_since_active: int | None

    skill_match: float
    experience_match: float
    retrieval_search_experience: float
    embeddings_experience: float
    vector_db_experience: float
    ranking_search_system_experience: float
    product_company_experience: float
    startup_experience: float
    consulting_penalty: float
    behavioral_signal_score: float
    recruiter_activity_score: float
    availability_score: float
    career_growth_score: float
    career_consistency_score: float
    education_score: float
    certification_score: float
    location_score: float
    notice_period_score: float
    honeypot_risk_score: float
    startup_product_company_score: float = 0.0

    def model_features(self) -> dict[str, float]:
        """Return only normalized values intended for scoring models."""
        names = (
            "skill_match", "experience_match", "retrieval_search_experience",
            "embeddings_experience", "vector_db_experience", "ranking_search_system_experience",
            "product_company_experience", "startup_experience", "consulting_penalty",
            "behavioral_signal_score", "recruiter_activity_score", "availability_score",
            "career_growth_score", "career_consistency_score", "education_score",
            "certification_score", "location_score", "notice_period_score", "honeypot_risk_score"
        )
        return {name: getattr(self, name) for name in names}

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeatureEngineer:
    """Convert a raw candidate into stable features in the closed interval [0, 1]."""

    SERVICES_COMPANIES = {
        "tcs", "tata consultancy services", "infosys", "wipro", "accenture",
        "cognizant", "capgemini", "hcl", "hcl technologies", "tech mahindra",
        "mindtree", "mphasis", "genpact",
    }
    PRODUCT_COMPANIES = {
        "swiggy", "razorpay", "cred", "zomato", "flipkart", "meesho", "nykaa",
        "inmobi", "policybazaar", "ola", "zoho", "paytm", "freshworks", "phonepe",
        "dream11", "hooli", "pied piper", "initech", "stark industries",
        "wayne enterprises", "globex inc", "rephrase.ai", "sarvam ai", "observe.ai",
        "haptik", "krutrim", "glance", "wysa",
    }
    SKILL_ALIASES = {
        "embeddings": ("embedding", "sentence-transformer", "bge", "e5"),
        "retrieval": ("retrieval", "information retrieval", "rag", "search"),
        "vector databases": ("vector database", "vector db", "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch", "elasticsearch"),
        "hybrid search": ("hybrid search", "hybrid retrieval", "bm25", "dense retrieval"),
        "python": ("python", "pytorch", "scikit-learn"),
        "ranking evaluation": ("ndcg", "mrr", "mean average precision", "ranking evaluation", "offline evaluation"),
        "a/b testing": ("a/b test", "ab test", "online experiment"),
    }
    RETRIEVAL_TERMS = ("retrieval", "information retrieval", "search engine", "search system", "rag", "bm25", "elasticsearch", "opensearch", "faiss", "milvus", "pinecone", "qdrant", "weaviate", "recommendation")
    EMBEDDING_TERMS = ("embedding", "sentence-transformer", "bge", "e5", "dense vector", "semantic search", "vector search")
    VECTOR_DB_TERMS = ("pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch", "elasticsearch", "vector database", "vector db", "chromadb", "chroma")
    RANKING_TERMS = ("ranking", "ranker", "learning-to-rank", "recommendation system", "recommender", "ndcg", "mrr", "map@", "a/b test", "offline evaluation")

    def __init__(self, job: JobDescription, *, reference_date: date | None = None) -> None:
        self.job = job
        self.reference_date = reference_date or date.today()

    def transform(self, candidate: Mapping[str, Any]) -> CandidateFeatures:
        profile = _mapping(candidate.get("profile"))
        careers = [_mapping(item) for item in _sequence(candidate.get("career_history"))]
        skills = [_mapping(item) for item in _sequence(candidate.get("skills"))]
        signals = _mapping(candidate.get("redrob_signals"))
        certifications = [_mapping(item) for item in _sequence(candidate.get("certifications"))]
        education = [_mapping(item) for item in _sequence(candidate.get("education"))]

        skill_names = frozenset(str(skill.get("name", "")).strip().casefold() for skill in skills if skill.get("name"))
        career_text = " ".join(
            str(value) for career in careers
            for value in (career.get("title", ""), career.get("description", ""), career.get("industry", ""))
        ).casefold()
        profile_text = " ".join(str(profile.get(key, "")) for key in ("headline", "summary", "current_title", "current_industry")).casefold()
        skill_text = " ".join(skill_names)
        searchable_text = f"{profile_text} {career_text} {skill_text}".strip()

        years = _number(profile.get("years_of_experience"))
        days_since_active = self._days_since(signals.get("last_active_date"))
        open_to_work = bool(signals.get("open_to_work_flag", False))
        response_rate = _clamp(_number(signals.get("recruiter_response_rate")))
        notice_period = max(0, int(_number(signals.get("notice_period_days"))))

        prod_score = self._product_company_experience(careers)
        startup_score = self._startup_experience(careers)

        return CandidateFeatures(
            candidate_id=str(candidate.get("candidate_id", "")),
            current_title=str(profile.get("current_title", "")),
            location=str(profile.get("location", "")),
            country=str(profile.get("country", "")),
            years_experience=years,
            skill_names=skill_names,
            searchable_text=searchable_text,
            current_company=str(profile.get("current_company", "")),
            current_industry=str(profile.get("current_industry", "")),
            career_count=len(careers),
            open_to_work=open_to_work,
            recruiter_response_rate=response_rate,
            notice_period_days=notice_period,
            preferred_work_mode=str(signals.get("preferred_work_mode", "")),
            willing_to_relocate=bool(signals.get("willing_to_relocate", False)),
            days_since_active=days_since_active,
            
            skill_match=self._skill_match(profile_text, career_text, skill_text),
            experience_match=self._experience_match(years),
            retrieval_search_experience=self._evidence_score(career_text, profile_text, skill_text, self.RETRIEVAL_TERMS),
            embeddings_experience=self._evidence_score(career_text, profile_text, skill_text, self.EMBEDDING_TERMS),
            vector_db_experience=self._evidence_score(career_text, profile_text, skill_text, self.VECTOR_DB_TERMS),
            ranking_search_system_experience=self._evidence_score(career_text, profile_text, skill_text, self.RANKING_TERMS),
            product_company_experience=prod_score,
            startup_experience=startup_score,
            consulting_penalty=self._consulting_penalty(careers),
            behavioral_signal_score=self._behavioral_score(signals),
            recruiter_activity_score=self._recruiter_activity(signals),
            availability_score=self._availability(open_to_work, response_rate, notice_period, days_since_active),
            career_growth_score=self._career_growth(careers),
            career_consistency_score=self._career_consistency(careers, years),
            education_score=self._education_score(education),
            certification_score=self._certification_score(certifications),
            location_score=self._location_score(profile, signals),
            notice_period_score=self._notice_period_score(notice_period),
            honeypot_risk_score=self._honeypot_risk(candidate, careers, skills, years),
            startup_product_company_score=(prod_score + startup_score) / 2.0,
        )

    def transform_many(self, candidates: Iterable[Mapping[str, Any]]) -> Iterator[CandidateFeatures]:
        for candidate in candidates:
            yield self.transform(candidate)

    def _skill_match(self, profile_text: str, career_text: str, skill_text: str) -> float:
        requirements = self.job.required_terms
        if not requirements:
            return 0.0
        scores: list[float] = []
        for requirement in requirements:
            aliases = self.SKILL_ALIASES.get(requirement.casefold(), (requirement.casefold(),))
            if any(alias in career_text for alias in aliases):
                scores.append(1.0)
            elif any(alias in profile_text for alias in aliases):
                scores.append(0.7)
            elif any(alias in skill_text for alias in aliases):
                scores.append(0.45)
            else:
                scores.append(0.0)
        return _clamp(sum(scores) / len(scores))

    def _experience_match(self, years: float) -> float:
        if not self.job.experience:
            return 0.5
        requirement = self.job.experience
        preferred_low = requirement.preferred_minimum_years or requirement.minimum_years
        preferred_high = requirement.preferred_maximum_years or requirement.maximum_years
        if preferred_low <= years <= preferred_high:
            return 1.0
        if requirement.minimum_years <= years <= requirement.maximum_years:
            return 0.85
        distance = requirement.minimum_years - years if years < requirement.minimum_years else years - requirement.maximum_years
        return _clamp(0.75 - 0.25 * distance)

    @staticmethod
    def _evidence_score(career: str, profile: str, skills: str, terms: tuple[str, ...]) -> float:
        career_hits = sum(term in career for term in terms)
        profile_hits = sum(term in profile for term in terms)
        skill_hits = sum(term in skills for term in terms)
        return _clamp(0.65 * min(1.0, career_hits / 2) + 0.25 * min(1.0, profile_hits / 2) + 0.10 * min(1.0, skill_hits / 2))

    def _product_company_experience(self, careers: list[Mapping[str, Any]]) -> float:
        if not careers:
            return 0.0
        scores = []
        for career in careers:
            company = str(career.get("company", "")).casefold()
            industry = str(career.get("industry", "")).casefold()
            desc = str(career.get("description", "")).casefold()
            score = 0.15
            if company in self.PRODUCT_COMPANIES:
                score = 1.0
            elif company in self.SERVICES_COMPANIES:
                score = 0.0
            elif any(t in industry for t in ("software", "fintech", "e-commerce", "edtech", "food delivery", "saas")):
                score = 0.7
            if any(t in desc for t in ("product company", "real users", "production platform", "saas product", "product-based")):
                score = max(score, 0.8)
            scores.append(score)
        recent = scores[0]
        avg = sum(scores) / len(scores)
        return _clamp(0.6 * recent + 0.4 * avg)

    def _startup_experience(self, careers: list[Mapping[str, Any]]) -> float:
        if not careers:
            return 0.0
        scores = []
        for career in careers:
            size = str(career.get("company_size", ""))
            desc = str(career.get("description", "")).casefold()
            title = str(career.get("title", "")).casefold()
            score = 0.0
            if size in ("1-10", "11-50", "51-200"):
                score = 1.0
            elif size == "201-500":
                score = 0.5
            if any(t in desc or t in title for t in ("startup", "early-stage", "founding team", "founding engineer", "seed stage", "series a", "fast-paced", "scrappy")):
                score = max(score, 0.8)
            scores.append(score)
        recent = scores[0]
        avg = sum(scores) / len(scores)
        return _clamp(0.6 * recent + 0.4 * avg)

    def _consulting_penalty(self, careers: list[Mapping[str, Any]]) -> float:
        if not careers:
            return 0.0
        service_roles = sum(str(role.get("company", "")).casefold() in self.SERVICES_COMPANIES for role in careers)
        fraction = service_roles / len(careers)
        return _clamp(1.0 if service_roles == len(careers) else 0.75 * fraction)

    @staticmethod
    def _behavioral_score(signals: Mapping[str, Any]) -> float:
        completeness = _clamp(_number(signals.get("profile_completeness_score")) / 100)
        interview = _clamp(_number(signals.get("interview_completion_rate")))
        offer_raw = _number(signals.get("offer_acceptance_rate"), -1)
        offer = 0.5 if offer_raw < 0 else _clamp(offer_raw)
        github_raw = _number(signals.get("github_activity_score"), -1)
        github = 0.35 if github_raw < 0 else _clamp(github_raw / 100)
        assessments = _mapping(signals.get("skill_assessment_scores"))
        assessment = sum(_clamp(_number(value) / 100) for value in assessments.values()) / len(assessments) if assessments else 0.35
        verification = sum(bool(signals.get(key)) for key in ("verified_email", "verified_phone", "linkedin_connected")) / 3
        return _clamp(0.15 * completeness + 0.25 * interview + 0.10 * offer + 0.20 * github + 0.20 * assessment + 0.10 * verification)

    @staticmethod
    def _recruiter_activity(signals: Mapping[str, Any]) -> float:
        views = min(1.0, _number(signals.get("profile_views_received_30d")) / 100)
        appearances = min(1.0, _number(signals.get("search_appearance_30d")) / 300)
        saves = min(1.0, _number(signals.get("saved_by_recruiters_30d")) / 10)
        response = _clamp(_number(signals.get("recruiter_response_rate")))
        return _clamp(0.20 * views + 0.20 * appearances + 0.35 * saves + 0.25 * response)

    @staticmethod
    def _availability(open_to_work: bool, response: float, notice: int, days_since_active: int | None) -> float:
        recency = 0.25 if days_since_active is None else math.exp(-days_since_active / 90)
        notice_score = _clamp(1.0 - notice / 180)
        return _clamp(0.35 * float(open_to_work) + 0.25 * recency + 0.25 * response + 0.15 * notice_score)

    def _career_growth(self, careers: list[Mapping[str, Any]]) -> float:
        if not careers:
            return 0.0
        chronological = list(reversed(careers))
        tiers = []
        for role in chronological:
            title = str(role.get("title", "")).casefold()
            if any(t in title for t in ("lead", "principal", "founding", "architect", "head", "staff", "manager", "director")):
                tiers.append(3.0)
            elif any(t in title for t in ("senior", "sr.")):
                tiers.append(2.0)
            elif any(t in title for t in ("junior", "jr.", "associate", "intern", "trainee", "fresher")):
                tiers.append(1.0)
            else:
                tiers.append(1.5)
        
        if len(tiers) <= 1:
            return 0.5 if not tiers else _clamp(tiers[0] / 3.0)
        
        growth_factor = 0.5
        if tiers[-1] > tiers[0]:
            growth_factor += 0.3 * (tiers[-1] - tiers[0]) / 2.0
        elif tiers[-1] < tiers[0]:
            growth_factor -= 0.2
            
        avg_tenure_months = sum(_number(role.get("duration_months")) for role in careers) / len(careers)
        tenure_score = _clamp(avg_tenure_months / 36.0)
        return _clamp(0.7 * growth_factor + 0.3 * tenure_score)

    def _location_score(self, profile: Mapping[str, Any], signals: Mapping[str, Any]) -> float:
        location = str(profile.get("location", "")).casefold()
        country = str(profile.get("country", "")).casefold()
        preferred = tuple(item.casefold() for item in self.job.location_preferences)
        if any(place in location for place in preferred):
            return 1.0
        if country == "india" and bool(signals.get("willing_to_relocate")):
            return 0.8
        if country == "india":
            return 0.5
        if bool(signals.get("willing_to_relocate")):
            return 0.3
        return 0.1

    def _notice_period_score(self, notice_days: int) -> float:
        return _clamp(1.0 - (notice_days / 180.0))

    def _education_score(self, education: list[Mapping[str, Any]]) -> float:
        if not education:
            return 0.2
        tier_mapping = {
            "tier_1": 1.0,
            "tier_2": 0.8,
            "tier_3": 0.6,
            "tier_4": 0.4,
            "unknown": 0.2
        }
        best_score = 0.2
        for edu in education:
            tier = str(edu.get("tier", "unknown")).lower()
            score = tier_mapping.get(tier, 0.2)
            degree = str(edu.get("degree", "")).lower()
            if any(d in degree for d in ("phd", "doctorate", "doctor of")):
                score = min(1.0, score + 0.15)
            elif any(d in degree for d in ("master", "m.tech", "ms ", "m.s.", "mba")):
                score = min(1.0, score + 0.05)
            best_score = max(best_score, score)
        return _clamp(best_score)

    def _certification_score(self, certifications: list[Mapping[str, Any]]) -> float:
        if not certifications:
            return 0.0
        return _clamp(len(certifications) * 0.25)

    def _career_consistency(self, careers: list[Mapping[str, Any]], years: float) -> float:
        if not careers:
            return 0.0
        deductions = 0.0
        parsed: list[tuple[date, date, int]] = []
        short_roles = 0
        for role in careers:
            start = _parse_date(role.get("start_date"))
            end = _parse_date(role.get("end_date")) or self.reference_date
            stated = max(0, int(_number(role.get("duration_months"))))
            if not start or end < start:
                deductions += 0.25
                continue
            actual = _months_between(start, end)
            if abs(actual - stated) > 3:
                deductions += min(0.20, abs(actual - stated) / 120)
            if stated < 18 and not bool(role.get("is_current")):
                short_roles += 1
            parsed.append((start, end, stated))
        for older, newer in zip(careers[1:], careers[:-1]):
            older_end = _parse_date(older.get("end_date"))
            newer_start = _parse_date(newer.get("start_date"))
            if older_end and newer_start and older_end > newer_start:
                deductions += 0.08
        if len(careers) >= 3:
            deductions += 0.20 * (short_roles / len(careers))
        total_months = sum(item[2] for item in parsed)
        if years and abs(total_months / 12 - years) > 3:
            deductions += 0.15
        return _clamp(1.0 - deductions)

    def _honeypot_risk(self, candidate: Mapping[str, Any], careers: list[Mapping[str, Any]], skills: list[Mapping[str, Any]], years: float) -> float:
        risk = 0.0
        for role in careers:
            start = _parse_date(role.get("start_date"))
            end_value = role.get("end_date")
            end = _parse_date(end_value) or self.reference_date
            duration = int(_number(role.get("duration_months")))
            if start is None or end < start:
                risk += 0.35
            elif abs(_months_between(start, end) - duration) > 12:
                risk += 0.15
            if bool(role.get("is_current")) and end_value is not None:
                risk += 0.20
            if start and start > self.reference_date:
                risk += 0.35
        expert_zero = sum(str(skill.get("proficiency", "")).casefold() == "expert" and _number(skill.get("duration_months"), 0) == 0 for skill in skills)
        risk += min(0.5, expert_zero * 0.25)
        total_years = sum(max(0, _number(role.get("duration_months"))) for role in careers) / 12
        if years and abs(total_years - years) > 5:
            risk += 0.25
        salary = _mapping(_mapping(candidate.get("redrob_signals")).get("expected_salary_range_inr_lpa"))
        if salary and _number(salary.get("min")) > _number(salary.get("max")):
            risk += 0.4
        return _clamp(risk)

    def _days_since(self, value: Any) -> int | None:
        parsed = _parse_date(value)
        return max(0, (self.reference_date - parsed).days) if parsed else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> list[Any]:
    return value if isinstance(value, list) else list(value) if isinstance(value, tuple) else []


def _number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _parse_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _months_between(start: date, end: date) -> int:
    return max(0, (end.year - start.year) * 12 + end.month - start.month)
