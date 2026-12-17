# Campus Advisor

A LangGraph RAG assistant that answers campus questions about courses, student records, fees and scholarships, served with FastAPI and a dark-themed web UI.

## Architecture

```mermaid
flowchart LR
    C[classifier_node] --> A[academic_rag_node<br/>courses + students]
    C --> F[fee_rag_node<br/>fees + scholarships]
    C --> G[general_node<br/>out-of-scope]
    A --> R[response_node<br/>faithfulness check]
    F --> R
    G --> R
```

## Features

- Domain-partitioned TF-IDF retrieval over markdown files, chunked by `##` headings
- Conditional routing with a faithfulness check on the response
- Strict Pydantic request and response models
- Ragas-style evaluation and LangSmith tracing support

## Tech stack

Python, LangGraph, FastAPI, Pydantic, TF-IDF, Groq (`openai/gpt-oss-120b`)

## Project structure

```
app/
  main.py       # FastAPI app and endpoints
  graph.py      # state, nodes and router
  rag.py        # build_retriever()
  schemas.py    # Pydantic models
data/
  courses.md  students.md  fees.md
evaluate_rag.py
```

## Setup

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file (do not commit it):

```
GROQ_API_KEY=your_key
LANGSMITH_API_KEY=your_key       # optional, for tracing
LANGSMITH_TRACING=true           # optional
```

## Run

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

## API

| Endpoint | Purpose |
|---|---|
| `/api/health` | Service status |
| `/api/ask` | Ask a question |
| `/api/eval` | Evaluation results |

## Evaluation

```bash
python evaluate_rag.py
```

| Metric | Average (6 cases) |
|---|---|
| Context Precision | 0.94 |
| Faithfulness | 0.83 |
| Answer Relevancy | 0.92 |

The greeting case scores 0.00 on faithfulness because it has no retrieved context by design.

## Known limitation

A question needing both fee policy and student data (e.g. "What is the B.Tech tuition fee for Aarav Mehta after his scholarship?") is routed only to the fee branch, so the answer is incomplete. Planned fix: a cross-domain route that queries both retrievers when a student name is detected.

## Data

All records in `data/` are fictional sample data.
