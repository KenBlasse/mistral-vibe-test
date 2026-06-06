# Mistral Chat Plattform

Eine Plattform zum Chatten mit der **Mistral API** (Cloud) und **lokalen Mistral-Modellen** für RAG (Retrieval-Augmented Generation) mit Firmenunterlagen.

## 📁 Projektstruktur

```
KenBlasse__mistral-vibe-test/
├── backend/           # FastAPI Backend
│   ├── main.py        # API-Endpunkte
│   ├── models.py      # Pydantic-Modelle
│   ├── rag_utils.py   # RAG-Pipeline (FAISS + Sentence Transformers)
│   ├── local_model_utils.py  # Lokale Mistral-Modelle
│   ├── requirements.txt
│   └── .env.example
│
└── frontend/          # React + TypeScript Frontend
    ├── src/
    │   ├── components/
    │   │   ├── MistralChatTab.tsx  # Mistral API Chat
    │   │   ├── RAGChatTab.tsx      # Lokale RAG Chat
    │   │   ├── ChatMessage.tsx
    │   │   ├── ChatInput.tsx
    │   │   └── TabNavigation.tsx
    │   ├── types/
    │   │   └── index.ts
    │   ├── api.ts          # API-Client
    │   ├── App.tsx
    │   ├── main.tsx
    │   ├── index.css
    │   └── App.css
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    └── index.html
```

---

## 🚀 Schnellstart

### 1. Backend einrichten

#### Abhängigkeiten installieren
```bash
cd backend
pip install -r requirements.txt
```

#### Umgebungsvariablen konfigurieren
Kopiere `.env.example` zu `.env` und trage deinen Mistral API-Key ein:
```bash
cp .env.example .env
# Bearbeite .env mit deinem API-Key
```

#### Backend starten
```bash
cd backend
python main.py
```

Das Backend läuft auf `http://localhost:8000`.

---

### 2. Frontend einrichten

#### Abhängigkeiten installieren
```bash
cd frontend
npm install
```

#### Frontend starten
```bash
cd frontend
npm run dev
```

Das Frontend läuft auf `http://localhost:3000` und ist mit dem Backend verbunden.

---

## ⚙️ Konfiguration

### Backend (`.env`)
```env
# Mistral API Key (für Cloud-Chat)
MISTRAL_API_KEY=your_mistral_api_key_here

# Lokales Mistral-Modell (HF-Repo-ID oder lokaler Pfad)
LOCAL_MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3

# RAG-Einstellungen
RAG_EMBEDDING_MODEL=all-MiniLM-L6-v2
RAG_CHUNK_SIZE=512
RAG_OVERLAP=50

# Server-Einstellungen
HOST=0.0.0.0
PORT=8000
```

### Unterstützte Modelle
- **Mistral API**: `mistral-small-latest`, `mistral-medium-latest`, `mistral-large-latest` (siehe [Mistral-Modellübersicht](https://docs.mistral.ai/getting-started/models/))
- **Lokale Modelle**: vollständige HF-Repo-IDs wie `mistralai/Mistral-7B-Instruct-v0.3` oder `mistralai/Mixtral-8x7B-Instruct-v0.1`. Die Kurznamen `mistral-7b` / `mixtral-8x7b` werden automatisch auf diese IDs gemappt.

---

## 🎯 Funktionen

### 1. Mistral API Chat (Cloud)
- Chat mit den offiziellen Mistral-Modellen über die API
- Wähle zwischen verschiedenen Modellen (Tiny, Small, Medium, Large)
- Echtzeit-Chat mit Markdown-Unterstützung

### 2. Lokale RAG Chat
- **Dokumenten-Upload**: Lade Firmenunterlagen (PDF, TXT, DOCX) hoch
- **RAG-Pipeline**: 
  - Dokumenten-Chunking
  - Embedding mit Sentence Transformers
  - Vektor-Suche mit FAISS
  - Antwortgenerierung mit lokalem Mistral-Modell
- **Chat mit Kontext**: Das Modell beantwortet Fragen basierend auf den hochgeladenen Dokumenten

---

## 📡 API-Endpunkte

| Methode | Endpunkt | Beschreibung |
|---------|----------|--------------|
| POST | `/api/mistral/chat` | Chat mit Mistral API |
| POST | `/api/local/chat` | Chat mit lokalem Mistral-Modell |
| POST | `/api/rag/upload` | Dokument für RAG hochladen |
| POST | `/api/rag/chat` | RAG-Chat mit lokalem Modell |
| POST | `/api/rag/clear` | RAG-Index löschen |
| GET | `/api/health` | Health Check |

---

## 📦 Abhängigkeiten

### Backend
- Python 3.9+
- FastAPI
- Mistral AI Client
- Transformers (Hugging Face)
- Accelerate
- FAISS
- Sentence Transformers
- PyPDF2
- python-docx

### Frontend
- Node.js 18+
- React 18
- TypeScript
- Vite
- Axios
- React Markdown

---

## 🛠️ Entwicklung

### Backend-Tests
```bash
cd backend
# TODO: Tests hinzufügen
```

### Frontend-Tests
```bash
cd frontend
npm run lint
```

---

## 📝 Hinweise

1. **Lokale Modelle**: Das Laden lokaler Mistral-Modelle erfordert ausreichend RAM und optional eine GPU für bessere Performance.

2. **RAG-Dokumente**: Hochgeladene Dokumente werden in Chunks zerlegt und in einer FAISS-Datenbank gespeichert. Der Index bleibt zwischen den Sitzungen erhalten.

3. **API-Kosten**: Die Mistral API ist kostenpflichtig. Informiere dich über die aktuellen Preise auf [mistral.ai](https://mistral.ai).

4. **Sicherheit**: 
   - Bewahre deinen API-Key sicher auf
   - Lade keine sensiblen Dokumente in die RAG-Datenbank hoch

---

## 🤝 Beitrag

1. Fork das Repository
2. Erstelle einen Feature-Branch (`git checkout -b feature/neue-funktion`)
3. Commit deine Änderungen (`git commit -am 'Neue Funktion hinzugefügt'`)
4. Push zum Branch (`git push origin feature/neue-funktion`)
5. Erstelle einen Pull Request

---

## 📄 Lizenz

Dieses Projekt ist unter der MIT-Lizenz lizenziert.
