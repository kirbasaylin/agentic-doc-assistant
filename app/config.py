from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str

    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"

    chunk_size: int = 1000
    chunk_overlap: int = 150

    vector_store_path: Path = Path("./data/faiss_index")
    pdf_dir: Path = Path("./data/pdfs")

    top_k: int = 5
    temperature: float = 0.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
