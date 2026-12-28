"""100% Local Clinical RAG Assistant: SentenceTransformers + FAISS + Local Ollama."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from src.config import KNOWLEDGE_BASE_DIR

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
OLLAMA_BASE_URL = "http://localhost:11434"
PREFERRED_OLLAMA_MODELS = ("llama3.2", "qwen2.5", "qwen2.5-coder:7b", "mistral")


@dataclass
class DocumentChunk:
    doc_name: str
    chunk_id: int
    text: str


class LocalClinicalRAG:
    """FAISS-backed local clinical RAG pipeline with Ollama generation and source citations."""

    def __init__(
        self,
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        chunk_size: int = 550,
        chunk_overlap: int = 100,
    ) -> None:
        self.kb_dir = kb_dir
        self.embed_model_name = embed_model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: list[DocumentChunk] = []
        self.index: faiss.IndexFlatIP | None = None
        self._embedder: SentenceTransformer | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    def _chunk_text(self, text: str, doc_name: str) -> list[DocumentChunk]:
        cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        chunks: list[DocumentChunk] = []
        start = 0
        cid = 0
        while start < len(cleaned):
            end = min(len(cleaned), start + self.chunk_size)
            chunks.append(DocumentChunk(doc_name=doc_name, chunk_id=cid, text=cleaned[start:end]))
            if end == len(cleaned):
                break
            start = max(0, end - self.chunk_overlap)
            cid += 1
        return chunks

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts using SentenceTransformer, with TF-IDF fallback if model is uncached offline."""
        if self._embedder is None and not getattr(self, "_use_tfidf_fallback", False):
            try:
                self._embedder = SentenceTransformer(self.embed_model_name)
            except Exception:
                from sklearn.feature_extraction.text import TfidfVectorizer

                self._use_tfidf_fallback = True
                self._tfidf = TfidfVectorizer(stop_words="english")
        if getattr(self, "_use_tfidf_fallback", False):
            if not hasattr(self._tfidf, "vocabulary_"):
                mat = self._tfidf.fit_transform(texts).toarray().astype("float32")
            else:
                mat = self._tfidf.transform(texts).toarray().astype("float32")
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-10
            return (mat / norms).astype("float32")
        return self._embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    def build_index(self) -> int:
        """Load documents from knowledge_base/, embed chunks, and build FAISS index."""
        self.chunks = []
        files = sorted(list(self.kb_dir.glob("*.md")) + list(self.kb_dir.glob("*.txt")))
        for fpath in files:
            content = fpath.read_text(encoding="utf-8")
            self.chunks.extend(self._chunk_text(content, fpath.name))

        if not self.chunks:
            raise FileNotFoundError(f"No .md/.txt knowledge documents found in {self.kb_dir}")

        texts = [c.text for c in self.chunks]
        embeddings = self._encode(texts)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top_k grounded clinical chunks with cosine similarity scores."""
        if self.index is None:
            self.build_index()
        assert self.index is not None

        q_emb = self._encode([query])
        scores, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "doc_name": chunk.doc_name,
                    "chunk_id": chunk.chunk_id,
                    "score": round(float(score), 4),
                    "text": chunk.text,
                }
            )
        return results

    @staticmethod
    def detect_ollama_model() -> str | None:
        """Auto-detect an available local Ollama model via localhost:11434."""
        try:
            resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
            if resp.status_code != 200:
                return None
            models = [m["name"] for m in resp.json().get("models", [])]
            if not models:
                return None
            for pref in PREFERRED_OLLAMA_MODELS:
                for m in models:
                    if m.startswith(pref):
                        return m
            return models[0]
        except Exception:
            return None

    def answer_question(
        self,
        question: str,
        patient_context: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Answer a clinical question grounded in FAISS chunks + patient context via Ollama."""
        sources = self.retrieve(question, top_k=top_k)
        context_block = "\n\n".join(
            f"[Source: {s['doc_name']} | chunk {s['chunk_id']}]\n{s['text']}" for s in sources
        )

        patient_block = "No active patient screening loaded."
        if patient_context:
            top_bm = ", ".join(
                f"{b['feature']}={b['value']} (Z={b['z_score_vs_healthy']:+.2f})"
                for b in patient_context.get("top_biomarkers", [])[:5]
            )
            prolog_verdict = patient_context.get("prolog_verdict", "N/A")
            qg = patient_context.get("quality_gate", {})
            patient_block = (
                f"- Screening Label: {patient_context.get('predicted_label', 'N/A')}\n"
                f"- Calibrated ML Probability: {patient_context.get('pathology_probability', 0.0) * 100:.1f}%\n"
                f"- Quality Gate: {'PASS' if qg.get('passed') else 'REJECT'} (SNR={qg.get('snr_db', 'N/A')} dB)\n"
                f"- Top Biomarkers: {top_bm}\n"
                f"- SWI-Prolog Triage Verdict: {prolog_verdict}"
            )

        prompt = (
            "You are VoxPulse Clinical AI Assistant. Answer strictly using the provided Clinical Knowledge Base "
            "sources and Patient Screening Context. Cite source filenames in brackets (e.g. [02_ent_dysphonia_referral_sop.md]). "
            "If the question is outside ENT/vocal pathology or unsupported by the sources, refuse politely. "
            "Always end with: 'Clinical Decision Support — Not a Medical Diagnosis.'\n\n"
            f"### Patient Screening Context\n{patient_block}\n\n"
            f"### Retrieved Clinical Knowledge Base\n{context_block}\n\n"
            f"### Clinician Question\n{question}\n\nAnswer:"
        )

        ollama_model = self.detect_ollama_model()
        used_backend = "Extractive Fallback (Ollama offline)"
        if ollama_model:
            try:
                resp = requests.post(
                    f"{OLLAMA_BASE_URL}/api/generate",
                    json={"model": ollama_model, "prompt": prompt, "stream": False},
                    timeout=45,
                )
                if resp.status_code == 200:
                    answer_text = resp.json().get("response", "").strip()
                    if "Clinical Decision Support" not in answer_text:
                        answer_text += "\n\n*Clinical Decision Support — Not a Medical Diagnosis.*"
                    used_backend = f"Local Ollama ({ollama_model})"
                    return {
                        "answer": answer_text,
                        "sources": sources,
                        "backend": used_backend,
                    }
            except Exception:
                pass

        # Grounded extractive fallback when Ollama daemon is not running
        bullets = "\n".join(f"- **[{s['doc_name']}]** {s['text'][:240]}..." for s in sources)
        fallback_answer = (
            f"Based on the clinic knowledge base for your query:\n\n{bullets}\n\n"
            f"**Patient Context Summary:**\n{patient_block}\n\n"
            "*Clinical Decision Support — Not a Medical Diagnosis.*"
        )
        return {
            "answer": fallback_answer,
            "sources": sources,
            "backend": used_backend,
        }
