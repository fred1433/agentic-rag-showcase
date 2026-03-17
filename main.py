"""FastAPI server exposing the agentic RAG pipeline."""

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import RAGAgent
from retriever import VectorRetriever

app = FastAPI(
    title="Agentic RAG",
    description="An AI agent that reasons over a knowledge base using Claude tool-calling and ChromaDB.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_retriever() -> VectorRetriever:
    return VectorRetriever()


@lru_cache(maxsize=1)
def get_agent() -> RAGAgent:
    return RAGAgent(retriever=get_retriever())


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The question to ask the agent.")
    conversation_history: list[dict] | None = Field(
        default=None, description="Optional prior messages for multi-turn conversations."
    )


class IngestRequest(BaseModel):
    documents: list[dict] = Field(
        ...,
        description='List of {"id": str, "text": str, "metadata": dict} objects.',
        min_length=1,
    )


@app.post("/query")
def query(req: QueryRequest, agent: RAGAgent = Depends(get_agent)):
    """Ask the agent a question. It searches the knowledge base and reasons through the answer."""
    try:
        result = agent.run(req.question, req.conversation_history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"answer": result.answer, "steps": result.steps, "tool_calls": result.tool_calls}


@app.post("/ingest")
def ingest(req: IngestRequest, ret: VectorRetriever = Depends(get_retriever)):
    """Add documents to the knowledge base."""
    count = ret.add_documents(req.documents)
    return {"ingested": count, "total": ret.stats()["document_count"]}


@app.get("/stats")
def stats(ret: VectorRetriever = Depends(get_retriever)):
    """Return knowledge base statistics."""
    return ret.stats()


@app.get("/health")
def health():
    return {"status": "ok"}
