from typing import List

from fastapi import FastAPI, HTTPException
from langchain.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from src.chain import build_chain
from src.indexer import index_documents, load_docs_folder, scrape_url
from src.retriever import get_retriever, get_source_labels

app = FastAPI(title="Knowledge Base RAG API")

# ── Set up once at startup, reused across requests ─────
retriever = get_retriever()
chain, last_docs = build_chain(retriever)

# In-memory session store: { session_id: [messages] }
# NOTE: this resets if the server restarts. Fine for now.
sessions: dict[str, list] = {}


# ── Request/response schemas ───────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]


class IngestUrlRequest(BaseModel):
    url: str


# ── Endpoints ───────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if req.session_id not in sessions:
        sessions[req.session_id] = []

    chat_history = sessions[req.session_id]

    try:
        answer = chain.invoke({"question": req.message, "chat_history": chat_history})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    chat_history.append(HumanMessage(content=req.message))
    chat_history.append(AIMessage(content=answer))

    sources = get_source_labels(last_docs) if last_docs else []

    return ChatResponse(answer=answer, sources=sources)


@app.post("/ingest/docs")
def ingest_docs():
    documents = load_docs_folder()
    if not documents:
        raise HTTPException(status_code=400, detail="No documents found in ./docs")
    index_documents(documents, "docs/ folder")
    return {"status": "indexed", "files": len(documents)}


@app.post("/ingest/url")
def ingest_url(req: IngestUrlRequest):
    try:
        doc = scrape_url(req.url)
        index_documents([doc], req.url)
        return {"status": "indexed", "url": req.url}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}
