"""FastAPI application for the simplified Campus Advisor RAG + LangGraph API."""

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .graph import academic_retriever, build_graph, fee_retriever, get_llm_info
from .schemas import AskRequest, AskResponse, HealthResponse

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="Campus Advisor", version="2.0.0")
graph = build_graph()


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    provider, model = get_llm_info()
    return HealthResponse(
        status="ok",
        llm_provider=provider,
        llm_model=model,
        academic_chunks=len(academic_retriever.chunks),
        fee_chunks=len(fee_retriever.chunks),
        graph_nodes=["classifier", "academic_rag", "fee_rag", "general", "response"],
    )


@app.get("/api/eval")
def get_eval_results() -> dict:
    """Return saved Ragas-style evaluation results from eval_results.json."""
    eval_path = ROOT / "eval_results.json"
    if not eval_path.exists():
        return {"available": False, "cases": [], "averages": {}}
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    n = max(len(cases), 1)
    averages = {
        "context_precision": round(sum(c["context_precision"] for c in cases) / n, 2),
        "faithfulness": round(sum(c["faithfulness"] for c in cases) / n, 2),
        "answer_relevancy": round(sum(c["answer_relevancy"] for c in cases) / n, 2),
    }
    return {"available": True, "cases": cases, "averages": averages}


@app.get("/api/submission-pdf")
def download_submission_pdf():
    """Download the compiled SUBMISSION.pdf report."""
    pdf_path = ROOT / "SUBMISSION.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="SUBMISSION.pdf not found.")
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename="Campus_Advisor_Submission.pdf",
    )


@app.post("/api/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = graph.invoke({"question": question})
    return AskResponse(
        question=question,
        category=result.get("category", "general"),
        route_taken=result.get("route_taken", []),
        retrieved_docs=result.get("retrieved_docs", []),
        answer=result.get("answer", ""),
        is_faithful=result.get("is_faithful", False),
        faithfulness_note=result.get("faithfulness_note", ""),
    )


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
