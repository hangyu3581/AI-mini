from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from semiconductor_strategy.models import RetrievedChunk
from semiconductor_strategy.settings import COMPANY_CONFIGS, TECHNOLOGY_CONFIGS


@dataclass
class ChunkRecord:
    source_file: str
    page: int
    text: str
    technology: str
    company: str
    embedding: np.ndarray
    tokens: list[str]


class HybridRAG:
    def __init__(
        self,
        reference_dir: Path,
        embedding_model_name: str = "BAAI/bge-m3",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.reference_dir = reference_dir
        self.embedding_model_name = embedding_model_name
        self.reranker_model_name = reranker_model_name
        self.embedding_model: SentenceTransformer | None = None
        self.reranker: CrossEncoder | None = None
        self.records: list[ChunkRecord] = []
        self.bm25: BM25Okapi | None = None

    def build(self) -> None:
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        self.reranker = CrossEncoder(self.reranker_model_name)

        for pdf_path in sorted(self.reference_dir.glob("*.pdf")):
            reader = PdfReader(str(pdf_path))
            for page_no, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").replace("\x00", " ").strip()
                if not text:
                    continue
                for chunk in self._chunk_text(text):
                    technology = self._detect_technology(chunk)
                    if not technology:
                        continue
                    company = self._detect_company(chunk)
                    embedding = self._embed(chunk)
                    tokens = self._tokenize(chunk)
                    self.records.append(
                        ChunkRecord(
                            source_file=pdf_path.name,
                            page=page_no,
                            text=chunk,
                            technology=technology,
                            company=company,
                            embedding=embedding,
                            tokens=tokens,
                        )
                    )

        corpus_tokens = [record.tokens for record in self.records]
        self.bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    def search(self, query: str, technologies: list[str], top_k_per_tech: int = 5) -> tuple[list[RetrievedChunk], dict[str, float]]:
        if self.embedding_model is None or self.reranker is None or self.bm25 is None:
            raise RuntimeError("HybridRAG index is not built.")

        query_embedding = self._embed(query)
        query_tokens = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)

        results: list[RetrievedChunk] = []
        stage1_hits = 0
        reranked_hits = 0
        reciprocal_rank_total = 0.0
        eval_count = 0

        for technology in technologies:
            candidates = [(idx, record) for idx, record in enumerate(self.records) if record.technology == technology]
            if not candidates:
                continue
            primary_companies = next(
                config.primary_companies for config in TECHNOLOGY_CONFIGS if config.name == technology
            )

            scored = []
            for idx, record in candidates:
                dense_score = self._cosine_similarity(query_embedding, record.embedding)
                bm25_score = float(bm25_scores[idx]) if idx < len(bm25_scores) else 0.0
                hybrid_score = dense_score * 0.6 + self._normalize_bm25(bm25_score) * 0.4
                scored.append((hybrid_score, dense_score, bm25_score, idx, record))

            scored.sort(key=lambda item: item[0], reverse=True)
            stage1 = scored[: min(15, len(scored))]
            if stage1 and any(item[4].company in primary_companies for item in stage1[:top_k_per_tech]):
                stage1_hits += 1
            rerank_inputs = [(query, item[4].text) for item in stage1]
            rerank_scores = self.reranker.predict(rerank_inputs) if rerank_inputs else []
            reranked = []
            for rerank_score, item in zip(rerank_scores, stage1):
                reranked.append((float(rerank_score), item))
            reranked.sort(key=lambda item: item[0], reverse=True)

            first_relevant_rank = None
            for rank, (rerank_score, item) in enumerate(reranked[:top_k_per_tech], start=1):
                _, dense_score, bm25_score, _, record = item
                results.append(
                    RetrievedChunk(
                        source_file=record.source_file,
                        page=record.page,
                        technology=record.technology,
                        company=record.company,
                        dense_score=round(dense_score, 4),
                        bm25_score=round(bm25_score, 4),
                        hybrid_score=round(item[0], 4),
                        rerank_score=round(rerank_score, 4),
                        text=record.text,
                    )
                )
                is_relevant = record.company in primary_companies
                if is_relevant:
                    reranked_hits += 1
                    if first_relevant_rank is None:
                        first_relevant_rank = rank
                eval_count += 1

            if first_relevant_rank is not None:
                reciprocal_rank_total += 1.0 / first_relevant_rank

        metrics = {
            "hit_rate_at_k": round(reranked_hits / max(1, eval_count), 4),
            "stage1_hit_rate_at_k": round(stage1_hits / max(1, len(technologies)), 4),
            "mrr": round(reciprocal_rank_total / max(1, len(technologies)), 4),
        }
        return results, metrics

    def _embed(self, text: str) -> np.ndarray:
        assert self.embedding_model is not None
        return np.asarray(self.embedding_model.encode(text, normalize_embeddings=True))

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9\-\+\.]+", text.lower())

    def _chunk_text(self, text: str, max_len: int = 900) -> list[str]:
        clean = re.sub(r"\s+", " ", text)
        if len(clean) <= max_len:
            return [clean]
        sentences = re.split(r"(?<=[.!?])\s+", clean)
        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            if len(current) + len(sentence) + 1 > max_len:
                if current:
                    chunks.append(current.strip())
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            chunks.append(current.strip())
        return chunks

    def _detect_technology(self, text: str) -> str | None:
        lower = text.lower()
        for config in TECHNOLOGY_CONFIGS:
            if any(alias in lower for alias in config.aliases):
                return config.name
        return None

    def _detect_company(self, text: str) -> str:
        lower = text.lower()
        for config in COMPANY_CONFIGS:
            if any(alias in lower for alias in config.aliases):
                return config.name
        return "All"

    def _normalize_bm25(self, score: float) -> float:
        return max(0.0, min(1.0, score / 15.0))

    def _cosine_similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        if math.isclose(float(denom), 0.0):
            return 0.0
        return float(np.dot(left, right) / denom)
