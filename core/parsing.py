"""
LLM-powered document parsing using LangChain and Pydantic.
Extracts structured data from resume and job description text.
"""

from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from utils.config import GOOGLE_API_KEY, LLM_MODEL
from utils.schemas import Resume, JobDescription
from utils.utils import get_logger, clean_text, truncate_text

logger = get_logger(__name__)

class ResumeParser:
    """
    Uses LLM to extract structured data from resume text
    """

    def __init__(self):
        """
        Set up LLM, output parser, and prompt template for resume
        """
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required for LangChain parsing")

        self.llm = ChatGoogleGenerativeAI(
            model = LLM_MODEL,
            google_api_key = GOOGLE_API_KEY,
            temperature = 0.1,
        )

        self.output_parser = PydanticOutputParser(pydantic_object=Resume)

        self.prompt_template = PromptTemplate(
            template="""You are an expert resume parser. Given the following resume text, extract structured information.

Resume Text:
{resume_text}

{format_instructions}

Return a valid JSON object that matches the Resume schema exactly.""",
            input_variables=["resume_text"],
            partial_variables={"format_instructions": self.output_parser.get_format_instructions()}
        )

    def parse_resume(self, text: str, candidate_id: str) -> Dict[str, Any]:
        """
        Extract structured resume data (name, skills, experience, etc.) from text of the resume
        """
        cleaned_text = clean_text(text)
        cleaned_text = truncate_text(cleaned_text, 8000)

        chain = self.prompt_template | self.llm | self.output_parser

        parsed_resume = chain.invoke({"resume_text": cleaned_text})

        result = parsed_resume.model_dump()
        result.update({
            "candidate_id": candidate_id,
            "raw_text": text,
            "parsing_method": "langchain_structured"
        })

        return result


class JobParser:
    """
    Uses LLM to extract structured data from job description
    """

    def __init__(self):
        """
        Set up LLM, output parser, and prompt template for job description
        """
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required for LangChain parsing")

        self.llm = ChatGoogleGenerativeAI(
            model = LLM_MODEL,
            google_api_key = GOOGLE_API_KEY,
            temperature = 0.1,
        )

        self.output_parser = PydanticOutputParser(pydantic_object=JobDescription)

        self.prompt_template = PromptTemplate(
            template="""You are an expert job description parser. Given the following job text, extract structured information.

Job Description Text:
{job_text}

{format_instructions}

Return a valid JSON object that matches the JobDescription schema exactly.""",
            input_variables=["job_text"],
            partial_variables={"format_instructions": self.output_parser.get_format_instructions()}
        )

    def parse_job_description(self, text: str, jd_id: str) -> Dict[str, Any]:
        """
        Extract structured job description data (title, skills, requirements, etc.) from text of the job description
        """
        cleaned_text = clean_text(text)
        cleaned_text = truncate_text(cleaned_text, 8000)

        chain = self.prompt_template | self.llm | self.output_parser

        parsed_jd = chain.invoke({"job_text": cleaned_text})

        result = parsed_jd.model_dump()
        result.update({
            "jd_id": jd_id,
            "raw_text": text,
            "parsing_method": "langchain_structured"
        })

        return result


