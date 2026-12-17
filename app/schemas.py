"""Pydantic models for the Campus Advisor FastAPI endpoints."""

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="User question for Campus Advisor")


class RetrievedDoc(BaseModel):
    title: str
    source: str
    category: str
    score: float
    content: str


class AskResponse(BaseModel):
    question: str
    category: Literal["academic", "fee", "general"]
    route_taken: list[str]
    retrieved_docs: list[RetrievedDoc]
    answer: str
    is_faithful: bool
    faithfulness_note: str


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    llm_model: str
    academic_chunks: int
    fee_chunks: int
    graph_nodes: list[str]
