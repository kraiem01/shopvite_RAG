import logging
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .pipeline import create_rag_chain

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

qa_chain = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the RAG chain once when the server starts."""
    global qa_chain
    try:
        qa_chain = create_rag_chain()
        logger.info("RAG chain initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize RAG chain: {e}", exc_info=True)
        qa_chain = None
    yield


app = FastAPI(
    title="North Human Solutions - E-Commerce FAQ Assistant",
    description="API for the RAG-based FAQ assistant (powered by Groq + LangChain)",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Pydantic Models ---
class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: str  # "high", "medium", "low"


# --- Endpoints ---
@app.get("/health")
def read_health() -> dict:
    """Health check endpoint."""
    if qa_chain is None:
        raise HTTPException(status_code=500, detail="RAG chain not initialized")
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest) -> AnswerResponse:
    """
    Receives a question and returns an answer based on the document corpus.

    Args:
        request: The question request containing the user's query.

    Returns:
        AnswerResponse: Structured response with answer, sources, and confidence.

    Raises:
        HTTPException: If the chain is not initialized or an error occurs.
    """
    if qa_chain is None:
        raise HTTPException(
            status_code=500,
            detail="RAG chain could not be loaded. Please check server logs."
        )

    question: str = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question field cannot be empty.")

    try:
        logger.info(f"Received question: {question}")

        # Chain now expects {"question": "..."} and returns {"result": {...}, "source_documents": [...]}
        result = qa_chain.invoke({"question": question})

        parsed = result.get("result", {})

        # result is already a dict (JsonOutputParser handles parsing)
        answer: str = parsed.get("answer", "Impossible de traiter la réponse.")
        sources: List[str] = parsed.get("sources", [])
        confidence: str = parsed.get("confidence", "low")

        # Fallback: extract sources from retrieved docs if LLM returned none
        if not sources:
            source_docs = result.get("source_documents", [])
            sources = list(set(
                doc.metadata.get("source", "unknown")
                for doc in source_docs
                if doc.metadata.get("source")
            ))

        return AnswerResponse(answer=answer, sources=sources, confidence=confidence)

    except Exception as e:
        logger.error(f"Error processing question '{question}': {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the request."
        )