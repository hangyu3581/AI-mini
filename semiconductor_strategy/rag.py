from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from semiconductor_strategy.models import RetrievedChunk
from semiconductor_strategy.settings import COMPANIES, COMPANY_CONFIGS, TECHNOLOGIES, TECHNOLOGY_CONFIGS


@dataclass
class ChunkRecord:
    source_file: str
    page: int
    technology: str
    company: str
    text: str
    embedding: np.ndarray


class OpenSourceEmbeddingRAG:
    def __init__(self, reference_dir: Path, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.reference_dir = reference_dir
        self.model_name = model_name
        self.model: SentenceTransformer | None = None
        self.records: list[ChunkRecord] = []

    def build(self) -> None:
        self.model = SentenceTransformer(self.model_name)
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
                    self.records.append(
                        ChunkRecord(
                            source_file=pdf_path.name,
                            page=page_no,
                            technology=technology,
                            company=company,
                            text=chunk,
                            embedding=embedding,
                        )
                    )

    def search(self, query: str, technologies: list[str], top_k_per_tech: int = 5) -> list[RetrievedChunk]:
        if self.model is None:
            raise RuntimeError("RAG index is not built.")
        query_embedding = self._embed(query)
        results: list[RetrievedChunk] = []
        for technology in technologies:
            candidates = [record for record in self.records if record.technology == technology]
            scored = []
            for record in candidates:
                score = self._cosine_similarity(query_embedding, record.embedding)
                score += 0.12 if record.company != "All" else 0.0
                scored.append((score, record))
            scored.sort(key=lambda item: item[0], reverse=True)
            for score, record in scored[:top_k_per_tech]:
                results.append(
                    RetrievedChunk(
                        source_file=record.source_file,
                        page=record.page,
                        technology=record.technology,
                        company=record.company,
                        score=round(float(score), 4),
                        text=record.text,
                    )
                )
        return results

    def _embed(self, text: str) -> np.ndarray:
        assert self.model is not None
        return np.asarray(self.model.encode(text, normalize_embeddings=True))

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
            if any(keyword in lower for keyword in config.aliases):
                return config.name
        return "All"

    def _cosine_similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        if math.isclose(float(denom), 0.0):
            return 0.0
        return float(np.dot(left, right) / denom)
