from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException

from app.agent import build_agent
from app.config import get_settings
from app.ingestion import chunk_documents, load_pdfs
from app.memory import session_store
from app.schemas import (
    AgentStep,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceChunk,
)
from app.vector_store import build_vector_store, load_vector_store


class AppState:
    vector_store = None
    agent = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.vector_store = load_vector_store()
    if state.vector_store is not None:
        state.agent = build_agent(state.vector_store)
    yield


app = FastAPI(
    title="Agentic Documentation Assistant",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        vector_store_loaded=state.vector_store is not None,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    settings = get_settings()
    pdf_dir = Path(req.pdf_dir) if req.pdf_dir else settings.pdf_dir

    try:
        documents = load_pdfs(pdf_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    chunks = chunk_documents(documents)
    state.vector_store = build_vector_store(chunks)
    state.agent = build_agent(state.vector_store)

    return IngestResponse(
        files_processed=len({d.metadata.get("source") for d in documents}),
        chunks_created=len(chunks),
        vector_store_path=str(settings.vector_store_path),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if state.agent is None or state.vector_store is None:
        raise HTTPException(
            status_code=409,
            detail="No vector store loaded. Call POST /ingest first.",
        )

    session_id = req.session_id or str(uuid4())

    result = state.agent.invoke(
        {"input": req.question},
        config={"configurable": {"session_id": session_id}},
    )

    answer: str = result.get("output", "")
    intermediate = result.get("intermediate_steps", [])

    sources: list[SourceChunk] = []
    seen: set[tuple[str, int | None]] = set()
    top_k = req.top_k or get_settings().top_k

    for action, _obs in intermediate:
        if getattr(action, "tool", None) != "documentation_search":
            continue
        q = action.tool_input if isinstance(action.tool_input, str) else str(action.tool_input)
        docs = state.vector_store.similarity_search(q, k=top_k)
        for doc in docs:
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            key = (src, page)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                SourceChunk(
                    source=src,
                    page=page,
                    snippet=doc.page_content[:280].strip(),
                )
            )

    steps = [
        AgentStep(
            tool=getattr(action, "tool", None),
            input=getattr(action, "tool_input", None),
            observation_preview=str(observation)[:200],
        )
        for action, observation in intermediate
    ]

    return QueryResponse(answer=answer, sources=sources, session_id=session_id, steps=steps)


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str) -> dict[str, str]:
    session_store.clear(session_id)
    return {"status": "cleared", "session_id": session_id}
