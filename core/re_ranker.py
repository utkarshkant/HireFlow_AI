"""
AI-powered candidate evaluation and ranking system.
Uses LLM to assess candidate fit and provide detailed feedback.
"""

from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from utils.config import GOOGLE_API_KEY, LLM_MODEL, MAX_TEXT_LENGTH
from utils.schemas import Resume, JobDescription, CandidateEvaluation
from utils.utils import get_logger, truncate_text

logger = get_logger(__name__)

class LLMEvaluation(BaseModel):
    """The output structure from the Gemini LLM"""
    fit_score: int = Field(..., description="Overall fit score for the job, 0-100")
    strengths: List[str] = Field(default_factory=list, description="Up to 3 key strengths")
    gaps: List[str] = Field(default_factory=list, description="Up to 3 missing skills or experience")
    risks: List[str] = Field(default_factory=list, description="Potential red flags, if any")
    summary: str = Field(..., description="1-2 sentences for overall assessment")

class ReRanker:
    """LLM powered candidate evaluation or fall back to rule-based"""

    def __init__(self):
        """Initialize the LLM for candidate evaluation or fall back to rule-based"""
        self.llm = None
        self.structured_llm = None
        try:
            if not GOOGLE_API_KEY:
                return

            self.llm = ChatGoogleGenerativeAI(
                model = LLM_MODEL,
                google_api_key = GOOGLE_API_KEY,
                temperature = 0.1   # low temperature for consistent evaluation
            )

            self.structured_llm = self.llm.with_structured_output(LLMEvaluation)

        except Exception as e:
            logger.warning(f"Using rule-based evaluation because the LLM is unavailable: {e}.")
            self.llm = None
            self.structured_llm = None

    def evaluate_candidate(self, resume: Resume, jd: JobDescription) -> CandidateEvaluation:
        """Analyze candidate fit using LLM to generate evaluation"""
        if not self.structured_llm:
            return self.simple_evaluation(resume, jd)

        try:
            prompt = f"""You are an expert technical recruiter. Evaluate how well this candidate fits the job.

JOB TITLE: {jd.title}
JOB DESCRIPTION:
{truncate_text(jd.text, MAX_TEXT_LENGTH)}

CANDIDATE: {resume.name}
RESUME:
{truncate_text(resume.text, MAX_TEXT_LENGTH)}

Scoring guide for fit_score (0-100):
- 85-100: meets essentially all requirements, strong evidence
- 65-84: meets most requirements, minor gaps
- 40-64: partial match, notable gaps
- 0-39: poor match

Give up to 3 strengths, up to 3 gaps, any risks, and a 1-2 sentence summary.
Base every point only on evidence in the resume."""

            result: LLMEvaluation = self.structured_llm.invoke(prompt)

            return CandidateEvaluation(
                candidate_id = resume.candidate_id,
                fit_score = max(0, min(100, int(result.fit_score))),
                strengths = result.strengths[:3],
                gaps = result.gaps[:3],
                risks = result.risks[:5],
                summary = result.summary
            )

        except Exception as e:
            logger.error(f"AI Evaluation failed: {e}")
            return self.simple_evaluation(resume, jd)

    def simple_evaluation(self, resume: Resume, jd: JobDescription) -> CandidateEvaluation:
        """Fallback rule-based evaluation when LLM is unavailable"""
        strengths = []
        gaps = []

        if hasattr(resume, 'experience') and resume.experience:
            if hasattr(jd, 'min_experience') and jd.min_experience:
                if resume.experience >= jd.min_experience:
                    strengths.append(f"Meets required work experience")
                else:
                    gaps.append(f"Below required work experience")

        if jd.required_skills:
            resume_skills = [s.lower() for s in resume.skills]
            resume_text = resume.text.lower()
            matching = [r for r in jd.required_skills if r.lower() in resume_skills or r.lower() in resume_text]
            missing = [r for r in jd.required_skills if r not in matching]

            if matching:
                strengths.append(f"Has required skills: {', '.join(matching)}")
            if missing:
                gaps.append(f"Missing required skills: {', '.join(missing)}")

        fit_score = 50 + len(strengths) * 20 - len(gaps) * 15
        fit_score = max(0, min(100, fit_score))

        return CandidateEvaluation(
            candidate_id = resume.candidate_id,
            fit_score = fit_score,
            strengths = strengths[:3],
            gaps = gaps[:3],
            risks = [],
            summary = f"Basic evaluation: {len(strengths)} strengths, {len(gaps)} gaps"
        )

    def re_rank_candidates(self, candidates: List[Dict[str, Any]], jd: JobDescription) -> List[CandidateEvaluation]:
        """Evaluate and rank all candidates for the job by fit score"""
        if not candidates:
            return []

        resume_objects = []
        for candidate in candidates:
            if isinstance(candidate, dict):
                resume_data = {
                    "candidate_id": candidate.get("candidate_id", "Unknown"),
                    "name": candidate.get("name", "Unknown"),
                    "text": candidate.get("page_content", candidate.get("text", "")),
                    "skills": candidate.get("skills") or [],
                    "experience": candidate.get("experience"),
                }
                resume_objects.append(Resume(**resume_data))
            elif isinstance(candidate, Resume):
                resume_objects.append(candidate)

        evaluations = []
        for resume in resume_objects:
            evaluation = self.evaluate_candidate(resume, jd)
            if evaluation:
                evaluations.append(evaluation)

        evaluations.sort(key=lambda x: x.fit_score, reverse=True)

        return evaluations

    def is_available(self) -> bool:
        """Check if LLM is available for evaluation"""
        return self.llm is not None