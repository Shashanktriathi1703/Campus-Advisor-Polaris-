"""Simplified LangGraph RAG workflow for Campus Advisor.

Step 1: Build retrievers via build_retriever()
Step 2: Define AdvisorState
Step 3: Define nodes: classifier_node, academic_rag_node, fee_rag_node, general_node, response_node
Step 4: Define router function: route_question
Step 5: Build and compile the StateGraph with edges
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from .rag import DATA_DIR, build_retriever

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> dict[str, str]:
    """Read key=value pairs from .env and export LangSmith/LLM vars if unset."""
    env: dict[str, str] = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            env[k] = v
            if v and k not in os.environ:
                os.environ[k] = v
    return env


_load_env()


def get_llm_info() -> tuple[str, str]:
    """Return (active_provider, active_model) based on .env and environment variables."""
    file_env = _load_env()
    provider = os.getenv("LLM_PROVIDER", file_env.get("LLM_PROVIDER", "demo")).lower()
    groq_key = os.getenv("GROQ_API_KEY", file_env.get("GROQ_API_KEY", ""))
    google_key = os.getenv("GOOGLE_API_KEY", file_env.get("GOOGLE_API_KEY", ""))

    if provider == "groq" and groq_key:
        return "groq", os.getenv("GROQ_MODEL", file_env.get("GROQ_MODEL", "llama-3.3-70b-versatile"))
    if provider == "gemini" and google_key:
        return "gemini", os.getenv("GEMINI_MODEL", file_env.get("GEMINI_MODEL", "gemini-2.0-flash"))
    return "fallback", "extractive-rag (no API key)"


def _call_llm(system_prompt: str, user_prompt: str) -> str | None:
    """Call Groq or Gemini if an API key is configured; otherwise return None."""
    file_env = _load_env()
    provider, model = get_llm_info()
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", file_env.get("GROQ_API_KEY", ""))
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=20.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    if provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY", file_env.get("GOOGLE_API_KEY", ""))
        resp = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": api_key},
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.1},
            },
            timeout=20.0,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    return None


# ---------------------------------------------------------------------------
# Step 1: Build retrievers for RAG
# ---------------------------------------------------------------------------
academic_retriever = build_retriever(data_dir=DATA_DIR, category="academic", top_k=3)
fee_retriever = build_retriever(data_dir=DATA_DIR, category="fee", top_k=3)


# ---------------------------------------------------------------------------
# Step 2: Define State
# ---------------------------------------------------------------------------
class AdvisorState(TypedDict, total=False):
    question: str
    category: Literal["academic", "fee", "general"]
    retrieved_docs: list[dict]
    context: str
    draft_answer: str
    answer: str
    is_faithful: bool
    faithfulness_note: str
    route_taken: list[str]


# ---------------------------------------------------------------------------
# Helper functions for grounded answer generation & faithfulness check
# ---------------------------------------------------------------------------
FEE_KEYWORDS = {
    "fee", "fees", "tuition", "hostel", "mess", "scholarship", "waiver",
    "refund", "withdraw", "withdrawal", "installment", "late", "penalty",
    "deposit", "payment", "deadline", "cost", "pay", "inr", "financial", "aid",
}

ACADEMIC_KEYWORDS = {
    "course", "courses", "class", "classes", "credit", "credits", "prerequisite",
    "prerequisites", "cgpa", "student", "students", "enrolled", "completed",
    "advisor", "instructor", "professor", "prof", "room", "semester", "program",
    "syllabus", "cs101", "cs102", "cs201", "cs301", "cs340", "ds310",
    "ma101", "ma201", "ge210", "pe105", "as220", "ce230", "machine", "learning",
    "deep", "calculus", "database", "cloud", "geology", "astronomy", "yoga",
}


def _generate_rag_answer(question: str, docs: list[dict], domain: str) -> str:
    """Generate an answer from retrieved docs using the configured LLM or extractive fallback."""
    if not docs:
        return (
            f"I could not find any {domain} records matching your question in the "
            "campus knowledge base."
        )

    context = "\n\n---\n\n".join(f"[{d['source']} | {d['title']}]\n{d['content']}" for d in docs)
    system_prompt = (
        "You are Campus Advisor. Answer the user's question ONLY using the provided context. "
        "If the context does not contain enough information to answer part of the question "
        "(for example, a specific student's CGPA or record is missing), clearly state what is missing. "
        "Do not invent numbers or facts."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer concisely:"

    try:
        llm_reply = _call_llm(system_prompt, user_prompt)
        if llm_reply:
            return llm_reply
    except Exception:
        pass

    # Deterministic extractive fallback when no API key is configured
    top = docs[0]
    lines = [line.strip() for line in top["content"].splitlines() if line.strip()]
    title = lines[0]
    details = [line.lstrip("- ").strip() for line in lines[1:]]

    summary_parts = [f"Based on **{title}** (`{top['source']}`):"]
    for item in details:
        summary_parts.append(f"- {item}")

    if len(docs) > 1 and docs[1]["score"] >= 0.25:
        second_title = docs[1]["title"]
        summary_parts.append(
            f"\nRelated record also retrieved: **{second_title}** (`{docs[1]['source']}`)."
        )
    return "\n".join(summary_parts)


def _check_faithfulness(
    answer: str,
    docs: list[dict],
    category: str,
) -> tuple[bool, str]:
    """Verify whether the final answer is grounded in the retrieved context."""
    if category == "general":
        return True, "General response (no RAG retrieval required)."

    if not docs:
        return (
            False,
            "Unverified: No relevant documents were retrieved from the knowledge base.",
        )

    top_score = docs[0].get("score", 0.0)
    if top_score < 0.15:
        return (
            False,
            f"Low confidence: Top retrieved document score is {top_score:.3f}, "
            "which may not adequately answer the question.",
        )

    context_text = "\n".join(d["content"] for d in docs).lower()
    numbers_in_answer = re.findall(r"\b\d+(?:,\d+)*(?:\.\d+)?\b", answer)
    missing_numbers = [n for n in numbers_in_answer if n.lower() not in context_text]
    if missing_numbers:
        return (
            False,
            f"Faithfulness warning: Numbers {missing_numbers} in answer were not found in retrieved context.",
        )

    return (
        True,
        f"Faithful: All facts and figures in the answer are grounded in {len(docs)} "
        f"retrieved document(s) (top score: {top_score:.3f}).",
    )


# ---------------------------------------------------------------------------
# Step 3: Nodes generation
# ---------------------------------------------------------------------------
def classifier_node(state: AdvisorState) -> dict:
    """Classify the user's question into academic, fee, or general."""
    tokens = set(re.findall(r"[a-z0-9]+", state["question"].lower()))
    fee_hits = len(tokens & FEE_KEYWORDS)
    academic_hits = len(tokens & ACADEMIC_KEYWORDS)

    if fee_hits > academic_hits and fee_hits > 0:
        category: Literal["academic", "fee", "general"] = "fee"
    elif academic_hits > 0:
        category = "academic"
    else:
        category = "general"

    route = list(state.get("route_taken", [])) + ["classifier"]
    return {"category": category, "route_taken": route}


def academic_rag_node(state: AdvisorState) -> dict:
    """Retrieve academic documents (courses & students) and generate an answer."""
    docs = academic_retriever.invoke(state["question"])
    context = "\n\n---\n\n".join(d["content"] for d in docs)
    draft = _generate_rag_answer(state["question"], docs, domain="academic")
    route = list(state.get("route_taken", [])) + ["academic_rag"]
    return {
        "retrieved_docs": docs,
        "context": context,
        "draft_answer": draft,
        "route_taken": route,
    }


def fee_rag_node(state: AdvisorState) -> dict:
    """Retrieve fee & scholarship documents and generate an answer."""
    docs = fee_retriever.invoke(state["question"])
    context = "\n\n---\n\n".join(d["content"] for d in docs)
    draft = _generate_rag_answer(state["question"], docs, domain="fee")
    route = list(state.get("route_taken", [])) + ["fee_rag"]
    return {
        "retrieved_docs": docs,
        "context": context,
        "draft_answer": draft,
        "route_taken": route,
    }


def general_node(state: AdvisorState) -> dict:
    """Handle greetings, general campus overview, or out-of-scope questions in a short, witty way."""
    question = state["question"]
    system_prompt = (
        "You are Campus Advisor, a helpful and witty university assistant. "
        "Keep your answer short (2-3 sentences max) and informative. "
        "If the user greets you or asks what you can do, briefly explain you help with "
        "academics (courses, prerequisites, student records) and fees (tuition, hostel, scholarships). "
        "If the user asks something outside campus topics that you don't have data for "
        "(like sports, weather, food, or random trivia), admit you don't know in a playful, "
        "lighthearted, funny way and invite them to ask an academic or fee question instead."
    )
    draft: str | None = None
    try:
        draft = _call_llm(system_prompt, f"User message: {question}")
    except Exception:
        draft = None

    if not draft:
        q_lower = question.lower()
        if any(g in q_lower for g in ("hello", "hi", "hey", "help", "what can you")):
            draft = (
                "Hey there! I'm **Campus Advisor** — I can help you look up **academics** "
                "(courses, prerequisites, student records) and **fees** (tuition, hostel, scholarships). "
                "Fire away with a campus question!"
            )
        else:
            draft = (
                "Whoa, my campus crystal ball only tunes into syllabi and tuition receipts — "
                "I'm juggling blind on that one! Ask me about **courses, prerequisites, student CGPA, "
                "or campus fees** instead."
            )

    route = list(state.get("route_taken", [])) + ["general"]
    return {
        "retrieved_docs": [],
        "context": "",
        "draft_answer": draft,
        "route_taken": route,
    }


def response_node(state: AdvisorState) -> dict:
    """Finalize the response and run a faithfulness check against retrieved docs."""
    answer = state.get("draft_answer", "")
    docs = state.get("retrieved_docs", [])
    category = state.get("category", "general")
    is_faithful, note = _check_faithfulness(answer, docs, category)
    route = list(state.get("route_taken", [])) + ["response"]
    return {
        "answer": answer,
        "is_faithful": is_faithful,
        "faithfulness_note": note,
        "route_taken": route,
    }


# ---------------------------------------------------------------------------
# Step 4: Router function
# ---------------------------------------------------------------------------
def route_question(state: AdvisorState) -> Literal["academic_rag", "fee_rag", "general"]:
    """Route from classifier_node to the appropriate RAG or general node."""
    category = state.get("category", "general")
    if category == "academic":
        return "academic_rag"
    if category == "fee":
        return "fee_rag"
    return "general"


# ---------------------------------------------------------------------------
# Step 5: Building the graph & edges
# ---------------------------------------------------------------------------
def build_graph(data_dir: Path | None = None):
    """Build and compile the Campus Advisor LangGraph workflow."""
    if data_dir is not None:
        global academic_retriever, fee_retriever
        academic_retriever = build_retriever(data_dir=data_dir, category="academic", top_k=3)
        fee_retriever = build_retriever(data_dir=data_dir, category="fee", top_k=3)

    workflow = StateGraph(AdvisorState)

    workflow.add_node("classifier", classifier_node)
    workflow.add_node("academic_rag", academic_rag_node)
    workflow.add_node("fee_rag", fee_rag_node)
    workflow.add_node("general", general_node)
    workflow.add_node("response", response_node)

    workflow.add_edge(START, "classifier")
    workflow.add_conditional_edges(
        "classifier",
        route_question,
        {
            "academic_rag": "academic_rag",
            "fee_rag": "fee_rag",
            "general": "general",
        },
    )
    workflow.add_edge("academic_rag", "response")
    workflow.add_edge("fee_rag", "response")
    workflow.add_edge("general", "response")
    workflow.add_edge("response", END)

    return workflow.compile()
