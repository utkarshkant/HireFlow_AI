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

