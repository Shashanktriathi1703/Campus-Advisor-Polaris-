"""Simple TF-IDF RAG retriever built from campus markdown documents."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FILE_CATEGORIES: dict[str, str] = {
    "courses.md": "academic",
    "students.md": "academic",
    "fees.md": "fee",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "the", "to", "what", "when", "where", "which", "who", "will", "with",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class DocumentChunk:
    title: str
    source: str
    category: str
    content: str


def load_chunks(data_dir: Path = DATA_DIR, category: str | None = None) -> list[DocumentChunk]:
    """Load markdown files from data_dir and split each ## section into a chunk."""
    chunks: list[DocumentChunk] = []
    for filename, file_cat in FILE_CATEGORIES.items():
        if category and file_cat != category:
            continue
        path = data_dir / filename
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8")
        sections = re.split(r"(?m)^##\s+", raw)
        for sec in sections[1:]:
            lines = sec.strip().splitlines()
            if not lines:
                continue
            title = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            if body:
                chunks.append(
                    DocumentChunk(
                        title=title,
                        source=filename,
                        category=file_cat,
                        content=f"{title}\n{body}",
                    )
                )
    return chunks


class SimpleRetriever:
    """Lightweight TF-IDF cosine-similarity retriever over markdown chunks."""

    def __init__(self, chunks: list[DocumentChunk], top_k: int = 3):
        self.chunks = chunks
        self.top_k = top_k
        self._doc_tokens: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._doc_norms: list[float] = []
        self._fit()

    def _fit(self) -> None:
        df: Counter[str] = Counter()
        for chunk in self.chunks:
            # Boost title terms slightly so exact headings (e.g. CS301, Hostel) rank higher
            tokens = _tokenize(chunk.title) * 2 + _tokenize(chunk.content)
            counts = Counter(tokens)
            self._doc_tokens.append(counts)
            for term in counts:
                df[term] += 1

        n_docs = max(len(self.chunks), 1)
        self._idf = {
            term: math.log((1 + n_docs) / (1 + freq)) + 1.0
            for term, freq in df.items()
        }

        for counts in self._doc_tokens:
            sq_sum = sum(((1 + math.log(tf)) * self._idf[t]) ** 2 for t, tf in counts.items())
            self._doc_norms.append(math.sqrt(sq_sum) or 1.0)

    def invoke(self, query: str) -> list[dict]:
        """Return top-k matching chunks with normalized similarity scores."""
        q_counts = Counter(_tokenize(query))
        if not q_counts or not self.chunks:
            return []

        q_vec = {
            t: (1 + math.log(tf)) * self._idf.get(t, 0.0)
            for t, tf in q_counts.items()
            if t in self._idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0:
            return []

        scored: list[tuple[float, DocumentChunk]] = []
        for idx, chunk in enumerate(self.chunks):
            d_counts = self._doc_tokens[idx]
            dot = sum(
                q_w * ((1 + math.log(d_counts[t])) * self._idf[t])
                for t, q_w in q_vec.items()
                if t in d_counts
            )
            score = dot / (q_norm * self._doc_norms[idx])
            if score > 0.05:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "title": chunk.title,
                "source": chunk.source,
                "category": chunk.category,
                "score": round(score, 3),
                "content": chunk.content,
            }
            for score, chunk in scored[: self.top_k]
        ]


def build_retriever(
    data_dir: Path = DATA_DIR,
    category: str | None = None,
    top_k: int = 3,
) -> SimpleRetriever:
    """Step 1: Build a RAG retriever for the requested document category."""
    chunks = load_chunks(data_dir=data_dir, category=category)
    return SimpleRetriever(chunks=chunks, top_k=top_k)
