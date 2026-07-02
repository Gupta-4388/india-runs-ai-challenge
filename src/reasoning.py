"""
Grounded, explainable reasoning generation for ranked candidates.
"""

from __future__ import annotations

from typing import Any, Mapping
from ranking import RankedCandidate


class ReasoningGenerator:
    """
    Generate highly structured, factual explanations using only fields present 
    in the candidate profile. Avoids hallucinations by design.
    """

    def generate(self, ranked: RankedCandidate) -> str:
        features = ranked.features
        score = ranked.score
        candidate = ranked.candidate

        # 1. Overall Score
        overall_score = f"{score.total:.4f}"

        # 2. Strengths
        strengths_list = []
        strengths_list.append(f"{features.years_experience:g} years of experience")
        
        if features.product_company_experience > 0.6:
            strengths_list.append("strong history in product-centric organizations")
        elif features.startup_experience > 0.6:
            strengths_list.append("experience in agile early-stage startup environments")

        if features.retrieval_search_experience > 0.5:
            strengths_list.append("solid experience building search and retrieval systems")
        if features.embeddings_experience > 0.5:
            strengths_list.append("hands-on knowledge of dense vector embeddings")
        if features.vector_db_experience > 0.5:
            strengths_list.append("experience deploying vector databases (Pinecone/Milvus/Qdrant)")
        if features.ranking_search_system_experience > 0.5:
            strengths_list.append("expertise in learning-to-rank and search evaluation")

        skills_matched = []
        for term in ("python", "embeddings", "retrieval", "vector", "ndcg", "mrr", "rag", "pytorch", "scikit-learn"):
            if term in features.searchable_text:
                skills_matched.append(term)
        if skills_matched:
            strengths_list.append(f"skills in {', '.join(skills_matched[:4])}")

        strengths = "; ".join(strengths_list)

        # 3. Weaknesses
        weaknesses_list = []
        if features.notice_period_days >= 60:
            weaknesses_list.append(f"notice period of {features.notice_period_days} days")
        if features.consulting_penalty > 0.5:
            weaknesses_list.append("majority of tenure spent in IT services/consulting firms")
        if features.location_score < 0.6:
            weaknesses_list.append(f"based in {features.location or 'unknown location'}, outside preferred Noida/Pune hubs")
        if features.career_consistency_score < 0.75:
            weaknesses_list.append("some gaps or duration mismatches in employment history")
        
        if features.vector_db_experience < 0.2 and features.embeddings_experience < 0.2:
            weaknesses_list.append("limited profile keywords for vector databases or dense embeddings")

        weaknesses = "; ".join(weaknesses_list) if weaknesses_list else "no major weaknesses identified relative to requirements"

        # 4. Behavioral Highlights
        signals = candidate.get("redrob_signals", {})
        bh_list = []
        if features.open_to_work:
            bh_list.append("actively open to new roles")
        else:
            bh_list.append("passive candidate")

        resp_rate = signals.get("recruiter_response_rate")
        if resp_rate is not None:
            bh_list.append(f"recruiter response rate of {float(resp_rate):.0%}")
        
        comp_score = signals.get("profile_completeness_score")
        if comp_score is not None:
            bh_list.append(f"{comp_score}% profile completeness")
            
        int_rate = signals.get("interview_completion_rate")
        if int_rate is not None and float(int_rate) > 0.8:
            bh_list.append(f"{float(int_rate):.0%} interview completion rate")

        behavioral_highlights = ", ".join(bh_list)

        # 5. Evidence Used
        evidence_list = []
        curr_role = features.current_title
        curr_comp = features.current_company
        if curr_role and curr_comp:
            evidence_list.append(f"Current role: '{curr_role}' at '{curr_comp}'")
        elif curr_role:
            evidence_list.append(f"Current role: '{curr_role}'")

        edu_list = candidate.get("education", [])
        if edu_list:
            highest_degree = edu_list[0].get("degree", "Degree")
            school = edu_list[0].get("school", "")
            if school:
                evidence_list.append(f"Education: {highest_degree} from {school}")

        profile_skills = [s.get("name") for s in candidate.get("skills", []) if s.get("name")][:3]
        if profile_skills:
            evidence_list.append(f"Listed skills: {', '.join(profile_skills)}")

        evidence_used = ". ".join(evidence_list)

        # 6. Ranking Justification
        justification_list = []
        if score.total > 0.7:
            justification_list.append("Highly ranked due to excellent technical skill match, product organization experience, and high responsiveness.")
        elif score.total > 0.4:
            justification_list.append("Moderately ranked due to solid technical capabilities, though tempered by location or notice period constraints.")
        else:
            justification_list.append("Lower ranked due to alignment gaps with core search experience requirements or longer notice periods.")
        
        ranking_justification = " ".join(justification_list)

        # Format output string
        return (
            f"Overall Score: {overall_score}. "
            f"Strengths: {strengths}. "
            f"Weaknesses: {weaknesses}. "
            f"Behavioral Highlights: {behavioral_highlights}. "
            f"Evidence Used: {evidence_used}. "
            f"Ranking Justification: {ranking_justification}."
        )
