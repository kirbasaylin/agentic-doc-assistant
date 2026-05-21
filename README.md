# agentic-doc-assistant

RAG service for asking questions over a folder of PDFs. The agent searches a FAISS index, can refine its query, summarize long passages, and returns answers with citations.

## Stack

Python 3.10+, FastAPI, LangChain, FAISS, OpenAI.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# set OPENAI_API_KEY in .env
```

Drop your PDFs into `data/pdfs/`, then:

```bash
python -m scripts.ingest
uvicorn app.main:app --reload
```

Swagger UI at http://localhost:8000/docs.

## Endpoints

- `POST /ingest` — rebuilds the index from `data/pdfs/`
- `POST /query` — `{ "question": "...", "session_id": "optional" }`
- `DELETE /sessions/{id}` — clear chat history for a session
- `GET /health`

Example:

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "what is the default retry policy?", "session_id": "s1"}'
```

Response:

```json
{
  "answer": "Default is 3 retries with exponential backoff [1][2].",
  "sources": [
    {"source": "guide.pdf", "page": 14, "snippet": "..."}
  ],
  "session_id": "s1",
  "steps": [...]
}
```

## Config

All via env / `.env`:

| var | default |
| --- | --- |
| `OPENAI_API_KEY` | required |
| `EMBEDDING_MODEL` | `text-embedding-3-small` |
| `LLM_MODEL` | `gpt-4o-mini` |
| `CHUNK_SIZE` | 1000 |
| `CHUNK_OVERLAP` | 150 |
| `TOP_K` | 5 |
| `TEMPERATURE` | 0.0 |
| `VECTOR_STORE_PATH` | `./data/faiss_index` |
| `PDF_DIR` | `./data/pdfs` |

## Layout

```
app/
  main.py          FastAPI app
  agent.py         agent + memory wiring
  tools.py         documentation_search, summarize_passage
  vector_store.py  FAISS build/load
  ingestion.py     PDF -> chunks
  memory.py        per-session history
  config.py
  schemas.py
scripts/ingest.py
tests/test_api.py
```

## Tests

```bash
pytest -q
```

These don't call OpenAI — they cover routing and the no-index case.

## TODO

- Redis-backed session memory
- Reranker between retrieval and the LLM
- Streaming responses
- Eval set for retrieval@k
