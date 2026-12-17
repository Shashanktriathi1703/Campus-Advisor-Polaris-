# Campus Advisor

A clean, minimal **LangGraph + RAG + FastAPI** assistant for answering campus questions across academic records, fee policies, and general campus help.

## Architecture

```
START ──▶ classifier_node ──┬──▶ academic_rag_node ──┐
                            ├──▶ fee_rag_node      ──┼──▶ response_node ──▶ END
                            └──▶ general_node      ──┘
```

| Component | File | Purpose |
|---|---|---|
| RAG Retriever | `app/rag.py` | `build_retriever()` chunks markdown docs by `##` headings and ranks them with TF-IDF cosine similarity |
| LangGraph Workflow | `app/graph.py` | Defines `AdvisorState`, `classifier_node`, `academic_rag_node`, `fee_rag_node`, `general_node`, `response_node` (faithfulness check), and `route_question` |
| API Schemas | `app/schemas.py` | Pydantic models (`AskRequest`, `AskResponse`, `RetrievedDoc`, `HealthResponse`) |
| FastAPI Server | `app/main.py` | `GET /api/health`, `POST /api/ask`, `GET /api/eval`, and static UI serving |
| Dark Theme UI | `static/` | Interactive LangGraph route visualizer, retrieved RAG chunks, faithfulness check, and Ragas evaluation table |
| Evaluation Suite | `evaluate_rag.py` | Ragas-style evaluation (Context Precision, Faithfulness, Answer Relevancy) saving `eval_results.json` |

## Knowledge Base (`data/`)
- `data/courses.md` — 12 courses with credits, prerequisites, schedule, instructor, and room (`academic`)
- `data/students.md` — 8 student records with program, CGPA, completed/enrolled courses (`academic`)
- `data/fees.md` — B.Tech/BSc tuition, hostel & mess charges, late fees, scholarships, and refund policy (`fee`)

## Setup & Run

1. Install dependencies and start the FastAPI server:
```powershell
cd campus-advisor
py -m pip install -r requirements.txt
py -m uvicorn app.main:app --reload
```
*(Or use the workspace `.venv`: `..\.venv\Scripts\uvicorn.exe app.main:app --reload`.)*

2. Open **http://127.0.0.1:8000** in your browser.

*(Optional) Configure `.env` with `LLM_PROVIDER=groq` + `GROQ_API_KEY` (or `gemini` + `GOOGLE_API_KEY`), and optionally `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` for LangSmith trace logging.*

## How to Check Results

1. **In the Frontend UI (`http://127.0.0.1:8000`)**:
   - **Top Status Pills**: Confirm `API Online` and the active LLM (`groq` / `gemini` / `fallback`).
   - **LangGraph Execution Route**: Click any scenario chip or ask a question to watch which branch (`academic_rag_node`, `fee_rag_node`, or `general_node`) executed.
   - **Answer & Faithfulness Check**: Inspect the generated answer and whether all figures match the retrieved context.
   - **Retrieved Context (RAG)**: Inspect the exact markdown chunks and TF-IDF similarity scores.
   - **Ragas-Style Evaluation Results**: Scroll to the bottom table to view per-case and average **Context Precision**, **Faithfulness**, and **Answer Relevancy** loaded from `/api/eval`.

2. **Via Ragas-Style Evaluation Script**:
   ```powershell
   cd campus-advisor
   py evaluate_rag.py
   ```
   Prints per-case metrics and averages to the terminal and updates `eval_results.json` (automatically reflected in the UI).

3. **Via FastAPI Docs / Endpoints**:
   - Interactive Swagger UI: **http://127.0.0.1:8000/docs**
   - `GET /api/health` — system & LLM status
   - `POST /api/ask` — run a question through the graph
   - `GET /api/eval` — view saved Ragas evaluation metrics

4. **Via Automated Tests**:
   ```powershell
   cd campus-advisor
   py -m pytest -v
   ```
