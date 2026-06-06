import os
import tempfile
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List, Optional
import shutil

from models import (
    ChatMessage,
    ChatRequest,
    RAGChatRequest,
    DocumentUploadRequest,
    RAGResponse,
    HealthResponse,
)
from rag_utils import get_rag_pipeline
from local_model_utils import get_local_mistral, loaded_model_names

# Lade Umgebungsvariablen
from dotenv import load_dotenv
load_dotenv()

# Initialisiere FastAPI
app = FastAPI(
    title="Mistral Chat Plattform",
    description="API für Mistral Cloud-Chat und lokale RAG-Chats",
    version="1.0.0",
)

# CORS-Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialisiere Mistral API Client (mistralai >= 1.0, getestet mit 2.4.x)
mistral_client = None
_mistral_api_key = os.getenv("MISTRAL_API_KEY")
if _mistral_api_key:
    try:
        from mistralai.client import Mistral
        mistral_client = Mistral(api_key=_mistral_api_key)
    except ImportError:
        mistral_client = None


# --- Endpunkte für Mistral API Chat ---

@app.post("/api/mistral/chat", response_model=ChatMessage)
async def mistral_chat(request: ChatRequest):
    """Chat mit der Mistral API (Cloud)."""
    if mistral_client is None:
        raise HTTPException(
            status_code=503,
            detail="Mistral API Client nicht verfügbar (MISTRAL_API_KEY gesetzt?).",
        )

    try:
        # Konvertiere Nachrichtenformat für Mistral API
        mistral_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in request.messages
        ]

        response = await mistral_client.chat.complete_async(
            model=request.model,
            messages=mistral_messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        return ChatMessage(
            role="assistant",
            content=response.choices[0].message.content,
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler bei Mistral API: {str(e)}")


# --- Endpunkte für lokale Mistral-Modelle ---

@app.post("/api/local/chat", response_model=ChatMessage)
async def local_chat(request: ChatRequest):
    """Chat mit einem lokalen Mistral-Modell."""
    try:
        local_mistral = get_local_mistral(request.model)
        
        # Konvertiere Nachrichtenformat
        messages = [
            {"role": msg.role, "content": msg.content}
            for msg in request.messages
        ]
        
        response = local_mistral.chat(
            messages=messages,
            temperature=request.temperature,
            max_new_tokens=request.max_tokens,
        )
        
        return ChatMessage(
            role="assistant",
            content=response,
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler bei lokalem Modell: {str(e)}")


# --- Endpunkte für RAG ---

@app.post("/api/rag/upload", response_model=dict)
async def upload_document(
    file: UploadFile = File(...),
    document_name: Optional[str] = Form(None),
):
    """Lädt ein Dokument für RAG hoch."""
    try:
        # Speichere die Datei temporär. basename() verhindert Path-Traversal
        # über manipulierte Dateinamen (z. B. "../../etc/...").
        safe_name = os.path.basename(file.filename or "") or "upload"
        temp_dir = "temp_uploads"
        os.makedirs(temp_dir, exist_ok=True)

        file_path = os.path.join(temp_dir, safe_name)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Füge das Dokument zur RAG-Pipeline hinzu
        rag_pipeline = get_rag_pipeline()
        num_chunks = rag_pipeline.add_document(file_path, document_name)
        
        # Lösche die temporäre Datei
        os.remove(file_path)
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_added": num_chunks,
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Hochladen: {str(e)}")


@app.post("/api/rag/chat", response_model=RAGResponse)
async def rag_chat(request: RAGChatRequest):
    """Chat mit RAG (Retrieval + lokale Mistral-Modell)."""
    try:
        rag_pipeline = get_rag_pipeline()
        
        # Retrieval
        retrieved_chunks, _ = rag_pipeline.retrieve(request.query, top_k=request.top_k)
        
        # Erstelle Kontext für das lokale Modell
        context = "\n\n".join([f"[DOKUMENT] {chunk} [/DOKUMENT]" for chunk in retrieved_chunks])
        
        # Kombiniere Query mit Kontext
        prompt = f"""
        Beantworte die folgende Frage basierend auf den bereitgestellten Dokumenten.
        Wenn die Antwort nicht in den Dokumenten enthalten ist, sage: "Ich konnte keine relevante Information finden."
        
        Frage: {request.query}
        
        Kontext:
        {context}
        
        Antwort:
        """
        
        # Generiere Antwort mit lokalem Modell
        local_mistral = get_local_mistral(request.model)
        answer = local_mistral.generate(
            prompt,
            temperature=request.temperature,
            max_new_tokens=request.max_tokens,
        )
        
        return RAGResponse(
            answer=answer,
            retrieved_chunks=retrieved_chunks,
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler bei RAG-Chat: {str(e)}")


@app.post("/api/rag/clear")
async def clear_rag_index():
    """Löscht den RAG-Index."""
    try:
        rag_pipeline = get_rag_pipeline()
        rag_pipeline.clear_index()
        return {"status": "success", "message": "RAG-Index gelöscht."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Löschen: {str(e)}")


# --- Health Check ---

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health Check. Lädt keine Modelle, meldet nur bereits geladene."""
    return HealthResponse(
        status="healthy",
        local_models=loaded_model_names(),
    )


# --- Start ---

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
    )
