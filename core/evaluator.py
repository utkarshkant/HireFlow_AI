"""
RAGAS-based evaluation system for measuring search quality.
Evaluates retrieval and answer generation performance using standard metrics.

RAGAS uses an LLM as a "judge". We use RAGAS's modern API (ragas >= 0.4):
    - llm_factory(...) + the official google-genai client  -> Gemini judge LLM
    - GoogleEmbeddings(...)                                 -> Gemini embeddings
    - metric classes from ragas.metrics.collections, scored with metric.batch_score(...)

One RAGAS sample is built per retrieved candidate:
    user_input          -> the recruiter's query
    retrieved_contexts  -> the candidate's resume text (what retrieval returned)
    response            -> the system's answer about that candidate
    reference           -> the "ground truth": what a relevant candidate should have
"""

from typing import Dict, Any, List, Optional
import pandas as pd
from dataclasses import dataclass
from core.search_router import SearchRouter
from utils.config import GOOGLE_API_KEY, LLM_MODEL, MAX_TEXT_LENGTH, EMBEDDING_MODEL
from utils.utils import get_logger, truncate_text
from google import genai
from google.genai import types as genai_types
from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings
from ragas.metrics.collections import (
    AnswerRelevancy, ContextPrecision, Faithfulness, AnswerCorrectness
)

logger = get_logger(__name__)

METRIC_INPUTS = {
    'answer_relevancy': ('user_input', 'response'),
    'context_precision': ('user_input', 'reference', 'retrieved_context'),
    'faithfulness': ('user_input', 'response', 'retrieved_context'),
    'answer_correctness': ('user_input', 'response', 'reference'),
}

@dataclass
class RAGEvaluationMetrics:
    """Container for RAGAS evaluation metrics with scoring (0 to 1)"""
    answer_relevancy: float
    context_precision: float
    faithfulness: float
    answer_correctness: float
    overall_score: float

    def to_dict(self) -> Dict[str, float]:
        """Convert metrics into a dictionary format"""
        return {
            'answer_relevancy': self.answer_relevancy,
            'context_precision': self.context_precision,
            'faithfulness': self.faithfulness,
            'answer_correctness': self.answer_correctness,
            'overall_score': self.overall_score,
        }

class RAGEvalator:
    """RAGAS search quality evaluator"""

    def __init__(self, search_router: Optional[SearchRouter] = None):
        """Initializes RAGAS metrics and evaluation tracking"""
        self.search_router = search_router
        self.evaluation_history = []    # tracking all evaluation history
        self.ragas_metrics = {}

        self.judge_llm = None
        self.judge_embeddings = None
        if GOOGLE_API_KEY:
            try:
                client = genai.Client(
                    api_key = GOOGLE_API_KEY,
                    http_options=genai_types.HttpOptions(
                        api_version="v1beta",
                        retry_options=genai_types.HttpRetryOptions(
                            attempts=5, 
                            initial_delay=5,
                            max_delay=60, 
                            http_status_codes=[429, 500, 603]
                        ),
                    ),
                )
                self.judge_llm = llm_factory(
                    LLM_MODEL, 
                    provider="google", 
                    client=client, 
                    temperature=0.1
                )
                self.judge_embeddings = GoogleEmbeddings(
                    client=client,
                    model=EMBEDDING_MODEL.removeprefix("models/")
                )
                self.ragas_metrics = {
                    'answer_relevancy': AnswerRelevancy(llm=self.judge_llm, embeddings=self.judge_embeddings),
                    'context_precision': ContextPrecision(llm=self.judge_llm),
                    'faithfulness': Faithfulness(llm=self.judge_llm),
                    'answer_correctness': AnswerCorrectness(llm=self.judge_llm, embeddings=self.judge_embeddings),
                }

            except Exception as e:
                logger.error(f"Could not set up RAGAS Evaluator Judge: {e}")

    def evaluate_search_quality(self, 
                                query: str, 
                                expected_skills: List[str], 
                                search_mode: str = "deep", 
                                top_k: int = 5) -> RAGEvaluationMetrics:
        """Run search and evaluate results using RAGAS"""
        try:
            if self.search_router is None:
                self.search_router = SearchRouter()
            search_result = self.search_router.search(query, top_k, search_mode=search_mode)

            if not search_result.get('results'):
                logger.warning("No search results to evaluate")
                return self.create_default_metrics()

            candidates = search_result['results']
            return self.evaluate_with_ragas(query, candidates, expected_skills)

        except Exception as e:
            logger.error(f"Search quality evaluation failed: {e}")
            return self.create_default_metrics()

    def create_default_metrics(self) -> RAGEvaluationMetrics:
        """Failsafe - Return zero metrics when search fails"""
        return RAGEvaluationMetrics(
            answer_relevancy = 0.0,
            context_precision = 0.0,            
            faithfulness = 0.0,
            answer_correctness = 0.0,
            overall_score = 0.0
        )

    def evaluate_with_ragas(self, 
                            query: str,
                            candidates: List[Dict],
                            expected_skills: List[str]) -> RAGEvaluationMetrics:
        """Run RAGAS evaluation on search results and calculate final metrics"""
        if not self.ragas_metrics:
            raise RuntimeError("RAGAS requires GOOGLE_API_KEY")

        samples = self.prepare_ragas_data(query, candidates, expected_skills)

        def mean_of(name: str) -> float:
            """Score every sample with one metric, then calculate the mean of all sample scores ignore the null values."""
            metric = self.ragas_metrics[name]
            inputs = [{field: s[field] for field in METRIC_INPUTS[name]} for s in samples]
            try:
                results = metric.batch_score(inputs)
            except Exception as e:
                logger.warning(f"RAGAS metric `{name}` failed: {e}")
                return 0.0

            values = [float(r.value) for r in results if r.value is not None and not pd.isna(r.value)]
            return sum(values) / len(values) if values else 0.0

        metrics = RAGEvaluationMetrics(
            answer_relevancy = mean_of('answer_relevancy'),
            context_precision = mean_of('context_precision'),            
            faithfulness = mean_of('faithfulness'),
            answer_correctness = mean_of('answer_correctness'),
            overall_score = mean_of('overall_score')
        )

        metrics.overall_score = self.calculate_overall_score(metrics)
        self.store_evaluation(query, metrics)

        return metrics

    def prepare_ragas_data(self, 
                           query: str,
                           candidates: List[Dict],
                           expected_skills: List[str]) -> List[Dict[str, Any]]:
        samples = []
        for candidate in candidates:
            metadata = candidate.get('metadata', {})
            name = candidate.get('name') or metadata.get('name', 'Candidate')
            resume_text = candidate.get('text') or metadata.get('page_content', '')

            context = truncate_text(" ".join(resume_text.split()), MAX_TEXT_LENGTH) or "No resume text"
            found = [s for s in expected_skills if s.lower() is resume_text.lower()]
            generated_answer = (
                f"{name} is a relevant candidate for '{query}'."
                f"Their resume shows: {', '.join(found) if found else 'none of the expected skills'}"
            )

            samples.append({
                'user_input': query,
                'retrieved_context': [context],
                'response': generated_answer,
                'reference': self.create_ground_truth(query, found, expected_skills)
            })

        return samples

    def create_ground_truth(self,
                            query: str,
                            found_skills: List[str],
                            expected_skills: List[str]) -> str:
        if not expected_skills:
            return f"A relevant candidate for '{query}'."

        match_percentage = len(found_skills) / len(expected_skills)
        if match_percentage >= 0.8:
            label = "Exact match"
        elif match_percentage >= 0.6:
            label = "Good match"
        elif match_percentage >= 0.4:
            label = "Moderate match"
        else:
            label = "Poor match"

        return(f"A relevant candidate for '{query}' should have : {', '.join(expected_skills)}"
               f"{label}: {len(found_skills) / len(expected_skills)} expected skills found")
    
    def calculate_overall_score(self, metrics: RAGEvaluationMetrics) -> float:
        weights = {
            'answer_relevancy': 0.3,
            'context_precision': 0.3,
            'faithfulness': 0.3,
            'answer_correctness': 0.3,
        }

        overall_score = (
            metrics.answer_relevancy * weights['answer_relevancy'] + 
            metrics.context_precision * weights['context_precision'] + 
            metrics.faithfulness * weights['faithfulness'] + 
            metrics.answer_correctness * weights['answer_correctness']
        )

        return overall_score

    def store_evaluation(self, query: str, metrics: RAGEvaluationMetrics):
        evaluation_record = {
            'query': query,
            'timestamp': pd.Timestamp.now(),
            'metrics': metrics.to_dict()
        }

        self.evaluation_history.append(evaluation_record)

    def get_evaluation_summary(self) -> Dict[str, Any]:
        if not self.evaluation_history:
            return {"message": "No evaluations performed"}

        avg_metrics = {}
        for metric in ['answer_relevancy', 'context_precision', 'faithfulness', 'answer_correctness', 'overall_score']:
            values = [record['metrics'][metric] for record in self.evaluation_history]
            avg_metrics[f'avg_{metric}'] = sum(values) / len(values)

        return {
            'total_evaluations': len(self.evaluation_history),
            'average_metrics': avg_metrics,
            'recent_evaluations': self.evaluation_history[-5:]
        }
                    
    def export_evaluations(self, filename: str = "rag_evaluations.csv") -> bool:
        if not self.evaluation_history:
            return False

        try:
            export_data = []
            for i, record in enumerate(self.evaluation_history):
                row = {
                    'evaluation_id': i+1,
                    'query': record['query'],
                    'timestamp': record['timestamp'],
                    **record['metrics']
                }
                export_data.append(row)

            df = pd.DataFrame(export_data)
            df.to_csv(filename, index=False)

            return True

        except Exception as e:
            logger.error(f"Failed to export evaluations: {e}")
            return False