"""Configuration management for HireFlow project."""

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()

class AppConfig(BaseSettings):
    """Minimal application configuration (only what's used).

    In pydantic-settings v2 the environment variable name is the field name
    (case-insensitive). `validation_alias` lets one setting accept several names.
    """

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = "hireflow"
    PINECONE_DIMENSION: int = 768          # gemini-embedding-001 supports 768 / 1536 / 3072
    PINECONE_METRIC: str = "cosine"

    # Accept either GOOGLE_API_KEY or GEMINI_API_KEY from the .env file
    GOOGLE_API_KEY: str = Field(default="", validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"))
    LLM_MODEL: str = "gemini-2.5-flash"
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"

    MAX_TEXT_LENGTH: int = 4000

config = AppConfig()

GOOGLE_API_KEY = config.GOOGLE_API_KEY
LLM_MODEL = config.LLM_MODEL
EMBEDDING_MODEL = config.EMBEDDING_MODEL

PINECONE_API_KEY = config.PINECONE_API_KEY
PINECONE_INDEX_NAME = config.PINECONE_INDEX_NAME
PINECONE_DIMENSION = config.PINECONE_DIMENSION
PINECONE_METRIC = config.PINECONE_METRIC

MAX_TEXT_LENGTH = config.MAX_TEXT_LENGTH
