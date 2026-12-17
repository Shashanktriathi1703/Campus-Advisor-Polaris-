"""Ragas-style RAG evaluation suite (+ optional LangSmith tracing) for Campus Advisor.

Computes three core RAG metrics per test case:
1. Context Precision: Did the retriever surface the expected source/section?
2. Faithfulness: Are all claims/numbers in the answer grounded in the retrieved context?
3. Answer Relevancy: Does the answer directly address the user's question?
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.graph import _call_llm, build_graph, get_llm_info

EVAL_CASES = [
    {
        "id": "Q1_ml_prereqs",
        "question": "What are the prerequisites and schedule for CS301 Machine Learning?",
        "expected_category": "academic",
        "expected_titles": ["CS301 Machine Learning"],
        "expected_terms": ["CS201", "MA201", "Tue", "Thu", "11:00"],
    },
    {
        "id": "Q2_cross_domain_fee_student",
        "question": "What is the B.Tech tuition fee for Aarav Mehta after his scholarship?",
        "expected_category": "fee",
        "expected_titles": ["B.Tech Tuition Fee", "Merit Scholarships and Fee Waivers", "Aarav Mehta"],
        "expected_terms": ["85,000", "93,500", "8.4"],
    },
    {
        "id": "Q3_deep_learning",
        "question": "Who teaches DS310 Deep Learning and what is the minimum CGPA?",
        "expected_category": "academic",
        "expected_titles": ["DS310 Deep Learning"],
        "expected_terms": ["Farhan Ali", "8.0"],
    },
    {
        "id": "Q4_refund_policy",
        "question": "What is the refund policy if I withdraw after 15 days?",
        "expected_category": "fee",
        "expected_titles": ["Refund and Withdrawal Policy"],
        "expected_terms": ["15", "caution deposit", "No tuition refund"],
    },
    {
        "id": "Q5_general_greeting",
        "question": "Hello! What can you help me with?",
        "expected_category": "general",
        "expected_titles": [],
        "expected_terms": ["academic", "fee"],
    },
    {
        "id": "Q6_general_out_of_scope",
        "question": "Who will win the cricket match tonight?",
        "expected_category": "general",
        "expected_titles": [],
        "expected_terms": [],
    },
]


def _judge_with_llm(question: str, context: str, answer: str) -> tuple[float, float] | None:
    """Use LLM-as-a-judge (Ragas-style) to score (faithfulness, answer_relevancy) in [0, 1]."""
    prompt = (
        "Score the RAG output strictly as JSON with two float keys between 0.0 and 1.0:\n"
        '- "faithfulness": 1.0 if every factual claim in Answer is supported by Context (or if Answer honestly states Context is missing), 0.0 if hallucinated.\n'
        '- "answer_relevancy": 1.0 if Answer directly and completely answers Question, 0.5 if partial/blocked by missing info, 0.0 if off-topic.\n'
        f"Question: {question}\n"
        f"Context:\n{context or '(none)'}\n\n"
        f"Answer:\n{answer}\n\n"
        "Return ONLY valid JSON."
    )
    try:
        raw = _call_llm("You are a strict RAG evaluator. Output only JSON.", prompt)
        if not raw:
            return None
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group(0))
        return round(float(data["faithfulness"]), 2), round(float(data["answer_relevancy"]), 2)
    except Exception:
        return None


def run_evaluation() -> list[dict]:
    graph = build_graph()
    provider, model = get_llm_info()
    print(f"Running Ragas-style Evaluation | LLM: {provider} ({model})\n")

    results: list[dict] = []
    for case in EVAL_CASES:
        out = graph.invoke({"question": case["question"]})
        docs = out.get("retrieved_docs", [])
        retrieved_titles = [d["title"] for d in docs]

        # 1. Context Precision (fraction of expected titles retrieved)
        exp_titles = case["expected_titles"]
        if not exp_titles:
            ctx_precision = 1.0 if not docs else 0.0
        else:
            hits = sum(1 for t in exp_titles if t in retrieved_titles)
            ctx_precision = round(hits / len(exp_titles), 2)

        # 2. Faithfulness & 3. Answer Relevancy
        judged = _judge_with_llm(case["question"], out.get("context", ""), out.get("answer", ""))
        if judged is not None:
            faithfulness, relevancy = judged
        else:
            faithfulness = 1.0 if out.get("is_faithful") else 0.0
            ans_lower = out.get("answer", "").lower()
            exp_terms = case["expected_terms"]
            relevancy = (
                round(sum(1 for t in exp_terms if t.lower() in ans_lower) / len(exp_terms), 2)
                if exp_terms
                else 1.0
            )

        row = {
            "id": case["id"],
            "category": out.get("category"),
            "route": " -> ".join(out.get("route_taken", [])),
            "context_precision": ctx_precision,
            "faithfulness": faithfulness,
            "answer_relevancy": relevancy,
            "answer_preview": out.get("answer", "").replace("\n", " ")[:120],
        }
        results.append(row)
        print(
            f"[{row['id']}] cat={row['category']} | ctx_prec={row['context_precision']:.2f} "
            f"| faith={row['faithfulness']:.2f} | rel={row['answer_relevancy']:.2f}"
        )

    avg_prec = sum(r["context_precision"] for r in results) / len(results)
    avg_faith = sum(r["faithfulness"] for r in results) / len(results)
    avg_rel = sum(r["answer_relevancy"] for r in results) / len(results)
    print(f"\nAVERAGES -> Context Precision: {avg_prec:.2f} | Faithfulness: {avg_faith:.2f} | Answer Relevancy: {avg_rel:.2f}")

    out_path = Path(__file__).resolve().parent / "eval_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_evaluation()
