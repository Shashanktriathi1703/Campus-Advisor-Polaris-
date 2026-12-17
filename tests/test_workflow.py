"""Tests for the simplified Campus Advisor RAG + LangGraph + FastAPI app."""

from fastapi.testclient import TestClient

from app.main import app
from app.rag import build_retriever

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["academic_chunks"] == 20  # 12 courses + 8 students
    assert data["fee_chunks"] == 6       # 6 fee sections


def test_academic_route():
    res = client.post(
        "/api/ask",
        json={"question": "What are the prerequisites and schedule for CS301 Machine Learning?"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["category"] == "academic"
    assert data["route_taken"] == ["classifier", "academic_rag", "response"]
    assert data["is_faithful"] is True
    assert "CS201" in data["answer"]
    assert data["retrieved_docs"][0]["title"] == "CS301 Machine Learning"


def test_fee_route():
    res = client.post(
        "/api/ask",
        json={"question": "What is the B.Tech tuition fee and merit scholarship policy?"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["category"] == "fee"
    assert data["route_taken"] == ["classifier", "fee_rag", "response"]
    assert data["is_faithful"] is True
    assert "85,000" in data["answer"]


def test_general_route():
    res = client.post("/api/ask", json={"question": "Hello! What can you help me with?"})
    assert res.status_code == 200
    data = res.json()
    assert data["category"] == "general"
    assert data["route_taken"] == ["classifier", "general", "response"]
    assert data["retrieved_docs"] == []
    assert data["is_faithful"] is True


def test_build_retriever_filtering():
    fee_ret = build_retriever(category="fee", top_k=2)
    docs = fee_ret.invoke("hostel mess charges")
    assert len(docs) >= 1
    assert all(d["category"] == "fee" for d in docs)


def test_eval_endpoint():
    res = client.get("/api/eval")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True
    assert len(data["cases"]) >= 6
    assert "context_precision" in data["averages"]


def test_submission_pdf_download():
    res = client.get("/api/submission-pdf")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content[:4] == b"%PDF"
