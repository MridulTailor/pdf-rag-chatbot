import sys
import time
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent import DocumentationAgent, create_code_chain
from config import (
    DOCS_FOLDER,
    PDF_FOLDER,
    RETRIEVAL_MODE,
    RETRIEVER_K,
    VECTORSTORE_PATH,
)
from core import (
    create_chat_model,
    create_llm_chain,
    create_retriever,
    format_answer_with_citations,
    get_markdown_files,
    get_pdf_files,
    load_chunk_artifact,
    load_or_create_vectorstore,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    repo_filter: str | None = None
    code_topic: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    latency_ms: float


class IngestResponse(BaseModel):
    indexed_files: int
    markdown_files: int
    pdf_files: int


app = FastAPI(title="Documentation RAG API", version="1.0.0")
_agent: DocumentationAgent | None = None
_agent_lock = Lock()


def _build_agent(force_reindex: bool = False) -> DocumentationAgent:
    global _agent
    with _agent_lock:
        if _agent is not None and not force_reindex:
            return _agent
        vectorstore = load_or_create_vectorstore(
            folder_path=PDF_FOLDER,
            vectorstore_path=VECTORSTORE_PATH,
            force_reindex=force_reindex,
        )
        chunks = load_chunk_artifact()
        llm = create_chat_model()
        answer_chain = create_llm_chain(llm=llm)
        retriever = create_retriever(
            vectorstore,
            chunks,
            mode=RETRIEVAL_MODE,
            retriever_k=RETRIEVER_K,
        )
        _agent = DocumentationAgent(
            retriever=retriever,
            answer_chain=answer_chain,
            code_chain=create_code_chain(llm),
        )
        return _agent


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {"status": "ok", "ready": _agent is not None}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="question must not be blank")
    try:
        agent = _build_agent()
        started = time.perf_counter()
        result = agent.run(
            request.question,
            repo_filter=request.repo_filter,
            code_topic=request.code_topic,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        formatted = format_answer_with_citations(
            {"answer": result.answer, "context": result.documents}
        )
        if isinstance(formatted, dict):
            answer = str(formatted["answer_text"])
            sources = [str(source) for source in formatted["sources_text"]]
        else:
            answer = formatted
            sources = []
        return AskResponse(
            answer=answer,
            sources=sources,
            trace=result.trace,
            needs_clarification=result.needs_clarification,
            latency_ms=round(latency_ms, 2),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Unable to answer request: {exc}") from exc


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    try:
        _build_agent(force_reindex=True)
        return IngestResponse(
            indexed_files=len(get_pdf_files(PDF_FOLDER)) + len(get_markdown_files(DOCS_FOLDER)),
            markdown_files=len(get_markdown_files(DOCS_FOLDER)),
            pdf_files=len(get_pdf_files(PDF_FOLDER)),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Indexing failed: {exc}") from exc
