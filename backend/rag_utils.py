import os
import re
import json
from typing import List, Optional, Tuple

from sentence_transformers import SentenceTransformer
import faiss
from pypdf import PdfReader
from docx import Document


class RAGPipeline:
    def __init__(
        self,
        embedding_model_name: str = None,
        chunk_size: int = None,
        overlap: int = None,
        index_path: str = "rag_index",
    ):
        self.embedding_model = SentenceTransformer(
            embedding_model_name or os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        )
        self.chunk_size = chunk_size or int(os.getenv("RAG_CHUNK_SIZE", 512))
        self.overlap = overlap or int(os.getenv("RAG_OVERLAP", 50))
        self.index_path = index_path
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.index = None
        self.documents: List[str] = []
        self._load_or_create_index()

    @property
    def _docs_path(self) -> str:
        return f"{self.index_path}_docs.json"

    def _load_or_create_index(self):
        """Lädt einen bestehenden FAISS-Index inkl. Chunks oder erstellt einen neuen."""
        if os.path.exists(self.index_path) and os.path.exists(self._docs_path):
            self.index = faiss.read_index(self.index_path)
            with open(self._docs_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)
            # Konsistenz erzwingen: Index und Chunk-Liste müssen gleich lang sein.
            if self.index.ntotal != len(self.documents):
                self._reset_index()
        else:
            self._reset_index()

    def _reset_index(self):
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []

    def _save_index(self):
        """Persistiert Index und Chunks atomar nebeneinander."""
        directory = os.path.dirname(self.index_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self._docs_path, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False)

    def _chunk_text(self, text: str) -> List[str]:
        """Zerlegt Text in überlappende Chunks."""
        if not text:
            return []
        chunks = []
        start = 0
        step = max(1, self.chunk_size - self.overlap)
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(text):
                break
            start += step
        return chunks

    def _clean_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _extract_text_from_pdf(self, file_path: str) -> str:
        reader = PdfReader(file_path)
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        return self._clean_text(text)

    def _extract_text_from_docx(self, file_path: str) -> str:
        doc = Document(file_path)
        text = "\n".join(para.text for para in doc.paragraphs)
        return self._clean_text(text)

    def _extract_text_from_txt(self, file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return self._clean_text(f.read())

    def _extract_text(self, file_path: str) -> str:
        lower = file_path.lower()
        if lower.endswith(".pdf"):
            return self._extract_text_from_pdf(file_path)
        elif lower.endswith(".docx"):
            return self._extract_text_from_docx(file_path)
        elif lower.endswith(".txt"):
            return self._extract_text_from_txt(file_path)
        raise ValueError(f"Nicht unterstützter Dateityp: {file_path}")

    def add_document(self, file_path: str, document_name: Optional[str] = None) -> int:
        """Extrahiert, chunked, embeddet und fügt ein Dokument zum Index hinzu."""
        text = self._extract_text(file_path)
        chunks = self._chunk_text(text)
        if not chunks:
            return 0

        embeddings = self.embedding_model.encode(
            chunks, convert_to_numpy=True
        ).astype("float32")

        # IndexFlatL2 unterstützt inkrementelles Hinzufügen direkt.
        self.index.add(embeddings)
        self.documents.extend(chunks)
        self._save_index()
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> Tuple[List[str], List[float]]:
        """Liefert die relevantesten Chunks für eine Abfrage."""
        if self.index.ntotal == 0:
            return [], []

        query_embedding = self.embedding_model.encode(
            [query], convert_to_numpy=True
        ).astype("float32")
        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, k)

        retrieved_chunks = [self.documents[i] for i in indices[0] if 0 <= i < len(self.documents)]
        scores = [float(d) for d in distances[0]]
        return retrieved_chunks, scores

    def clear_index(self):
        """Löscht Index und persistierte Chunks."""
        self._reset_index()
        for path in (self.index_path, self._docs_path):
            if os.path.exists(path):
                os.remove(path)


# Globale Instanz für die RAG-Pipeline
rag_pipeline = None


def get_rag_pipeline() -> RAGPipeline:
    """Gibt die globale RAG-Pipeline-Instanz zurück."""
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline
