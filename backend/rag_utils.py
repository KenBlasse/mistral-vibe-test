import os
import re
from typing import List, Optional, Tuple
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from PyPDF2 import PdfReader
from docx import Document
import hashlib


class RAGPipeline:
    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 512,
        overlap: int = 50,
        index_path: str = "rag_index",
    ):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.index_path = index_path
        self.index = None
        self.documents: List[str] = []
        self._load_or_create_index()

    def _load_or_create_index(self):
        """Lädt oder erstellt einen FAISS-Index."""
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            # Lade Dokumente aus einer Datei (einfache Implementierung)
            if os.path.exists(f"{self.index_path}_docs.txt"):
                with open(f"{self.index_path}_docs.txt", "r", encoding="utf-8") as f:
                    self.documents = f.read().split("\n")
        else:
            # Erstelle einen neuen Index
            dimension = self.embedding_model.get_sentence_embedding_dimension()
            self.index = faiss.IndexFlatL2(dimension)

    def _save_index(self):
        """Speichert den FAISS-Index und die Dokumente."""
        os.makedirs(os.path.dirname(self.index_path) if os.path.dirname(self.index_path) else ".", exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(f"{self.index_path}_docs.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(self.documents))

    def _chunk_text(self, text: str) -> List[str]:
        """Zerlegt Text in Chunks mit Überlappung."""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - self.overlap
        return chunks

    def _clean_text(self, text: str) -> str:
        """Bereinigt Text (entfernt überflüssige Leerzeichen, etc.)."""
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _extract_text_from_pdf(self, file_path: str) -> str:
        """Extrahiert Text aus einer PDF-Datei."""
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return self._clean_text(text)

    def _extract_text_from_docx(self, file_path: str) -> str:
        """Extrahiert Text aus einer DOCX-Datei."""
        doc = Document(file_path)
        text = ""
        for para in doc.paragraphs:
            text += para.text + "\n"
        return self._clean_text(text)

    def _extract_text_from_txt(self, file_path: str) -> str:
        """Extrahiert Text aus einer TXT-Datei."""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return self._clean_text(text)

    def _extract_text(self, file_path: str) -> str:
        """Extrahiert Text aus einer Datei (PDF, DOCX, TXT)."""
        if file_path.endswith(".pdf"):
            return self._extract_text_from_pdf(file_path)
        elif file_path.endswith(".docx"):
            return self._extract_text_from_docx(file_path)
        elif file_path.endswith(".txt"):
            return self._extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path}")

    def add_document(self, file_path: str, document_name: Optional[str] = None) -> int:
        """Fügt ein Dokument zur RAG-Datenbank hinzu."""
        text = self._extract_text(file_path)
        chunks = self._chunk_text(text)
        
        # Embeddings für Chunks berechnen
        embeddings = self.embedding_model.encode(chunks, convert_to_numpy=True)
        
        # Chunks und Embeddings zum Index hinzufügen
        if self.index.ntotal == 0:
            self.index.add(embeddings)
        else:
            # Für bestehende Indizes: Erweitern
            new_index = faiss.IndexFlatL2(self.index.d)
            new_index.add(self.index.reconstruct_n(0, self.index.ntotal))
            new_index.add(embeddings)
            self.index = new_index
        
        # Dokumente speichern
        self.documents.extend(chunks)
        self._save_index()
        
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> Tuple[List[str], List[float]]:
        """Retrieved die relevantesten Chunks für eine Abfrage."""
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_embedding, top_k)
        
        retrieved_chunks = [self.documents[i] for i in indices[0]]
        scores = [float(d) for d in distances[0]]
        
        return retrieved_chunks, scores

    def clear_index(self):
        """Löscht den Index und die Dokumente."""
        self.index = None
        self.documents = []
        if os.path.exists(self.index_path):
            os.remove(self.index_path)
        if os.path.exists(f"{self.index_path}_docs.txt"):
            os.remove(f"{self.index_path}_docs.txt")
        # Erstelle einen neuen Index
        dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(dimension)


# Globale Instanz für die RAG-Pipeline
rag_pipeline = None


def get_rag_pipeline():
    """Gibt die globale RAG-Pipeline-Instanz zurück."""
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline
