"""
Configuration settings for the Legal Contract Risk Analyzer.
All settings are loaded from environment variables with sensible defaults.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os


class Settings(BaseSettings):
    # Qdrant vector database settings
    QDRANT_URL: str = Field(
        default="http://localhost:6333",
        description="Qdrant server URL"
    )
    QDRANT_API_KEY: Optional[str] = Field(
        default=None,
        description="Qdrant API key for cloud deployments"
    )
    QDRANT_COLLECTION_NAME: str = Field(
        default="legal_contracts",
        description="Qdrant collection name"
    )

    # Embedding model settings
    EMBEDDING_MODEL: str = Field(
        default="sentence-transformers/all-mpnet-base-v2",
        description="HuggingFace embedding model name"
    )
    EMBEDDING_DIMENSION: int = Field(
        default=768,
        description="Embedding vector dimension"
    )

    # LLM settings
    LLM_MODEL: str = Field(
        default="mistralai/Mistral-7B-Instruct-v0.2",
        description="HuggingFace LLM model name for contract analysis"
    )
    LLM_MAX_TOKENS: int = Field(
        default=2048,
        description="Maximum tokens for LLM generation"
    )
    LLM_TEMPERATURE: float = Field(
        default=0.1,
        description="LLM temperature (low for deterministic legal analysis)"
    )

    # Vector store settings
    USE_FAISS: bool = Field(
        default=True,
        description="Use FAISS for development (True) or Qdrant for production (False)"
    )

    # RAG settings
    TOP_K: int = Field(
        default=5,
        description="Number of chunks to retrieve per query"
    )
    CHUNK_SIZE: int = Field(
        default=512,
        description="Token chunk size for document splitting"
    )
    CHUNK_OVERLAP: int = Field(
        default=50,
        description="Token overlap between chunks"
    )

    # Validation settings
    CONFIDENCE_THRESHOLD: float = Field(
        default=0.7,
        description="Minimum confidence score for risk issues"
    )
    GROUNDING_THRESHOLD: float = Field(
        default=0.8,
        description="Minimum fuzzy match threshold for grounding checks"
    )
    MAX_RETRIES: int = Field(
        default=2,
        description="Maximum retries for low-confidence analysis"
    )

    # MLflow settings
    MLFLOW_TRACKING_URI: str = Field(
        default="http://localhost:5000",
        description="MLflow tracking server URI"
    )
    MLFLOW_EXPERIMENT_NAME: str = Field(
        default="legal-contract-risk-analyzer",
        description="MLflow experiment name"
    )

    # API settings
    API_HOST: str = Field(default="0.0.0.0", description="API host")
    API_PORT: int = Field(default=8000, description="API port")
    ALLOWED_ORIGINS: list = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"],
        description="CORS allowed origins"
    )

    # File upload settings
    MAX_FILE_SIZE_MB: int = Field(
        default=50,
        description="Maximum file upload size in megabytes"
    )
    ALLOWED_EXTENSIONS: list = Field(
        default=[".pdf", ".docx"],
        description="Allowed file extensions for upload"
    )

    # Fine-tuning settings
    FINETUNED_MODEL_PATH: Optional[str] = Field(
        default=None,
        description="Path to fine-tuned LoRA adapters (if available)"
    )
    USE_FINETUNED_MODEL: bool = Field(
        default=False,
        description="Use fine-tuned model instead of base LLM"
    )

    # Logging
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore"
    }


# Singleton settings instance
settings = Settings()


def get_settings() -> Settings:
    """Return the global settings instance."""
    return settings
