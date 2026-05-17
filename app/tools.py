from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import Tool

from app.config import get_settings


def _format_docs(docs: list[Document], max_chars: int = 1800) -> str:
    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        header = f"[{i}] {source}" + (f" p.{page}" if page is not None else "")
        body = doc.page_content.strip().replace("\n\n", "\n")
        parts.append(f"{header}\n{body}")
    text = "\n\n".join(parts)
    return text[:max_chars]


def build_retrieval_tool(vector_store: FAISS, top_k: Optional[int] = None) -> Tool:
    settings = get_settings()
    k = top_k or settings.top_k

    def _retrieve(query: str) -> str:
        results = vector_store.similarity_search(query, k=k)
        if not results:
            return "No relevant passages found in the documentation."
        return _format_docs(results)

    return Tool(
        name="documentation_search",
        description=(
            "Search the indexed PDF documentation for passages relevant to a question. "
            "Input should be a focused natural-language query. Returns top matching "
            "passages with bracketed citation indices, source filename, and page number."
        ),
        func=_retrieve,
    )


def build_summarize_tool(llm) -> Tool:
    def _summarize(text: str) -> str:
        prompt = (
            "Summarize the following passage into 3-5 concise bullet points, "
            "preserving any key facts, numbers, or definitions:\n\n" + text
        )
        return llm.invoke(prompt).content

    return Tool(
        name="summarize_passage",
        description=(
            "Condense a long passage of retrieved text into 3-5 bullet points. "
            "Use after documentation_search when results are long."
        ),
        func=_summarize,
    )
