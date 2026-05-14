from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


def get_embeddings() -> OpenAIEmbeddings:
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )


def build_vector_store(
    documents: list[Document],
    persist_path: Optional[Path] = None,
) -> FAISS:
    settings = get_settings()
    persist_path = persist_path or settings.vector_store_path
    persist_path.mkdir(parents=True, exist_ok=True)

    vs = FAISS.from_documents(documents, get_embeddings())
    vs.save_local(str(persist_path))
    return vs


def load_vector_store(persist_path: Optional[Path] = None) -> Optional[FAISS]:
    settings = get_settings()
    persist_path = persist_path or settings.vector_store_path
    if not (persist_path / "index.faiss").exists():
        return None

    return FAISS.load_local(
        str(persist_path),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
