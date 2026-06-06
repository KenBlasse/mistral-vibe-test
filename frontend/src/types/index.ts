// Chat-Nachrichten-Typen
export interface ChatMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
}

// API-Request-Typen
export interface MistralChatRequest {
  messages: ChatMessage[];
  model?: string;
  temperature?: number;
  max_tokens?: number;
}

export interface RAGChatRequest {
  query: string;
  model?: string;
  temperature?: number;
  max_tokens?: number;
  top_k?: number;
}

// API-Response-Typen
export interface MistralChatResponse {
  role: string;
  content: string;
}

export interface RAGChatResponse {
  answer: string;
  retrieved_chunks?: string[];
}

export interface DocumentUploadResponse {
  status: string;
  filename: string;
  chunks_added: number;
}

export interface HealthResponse {
  status: string;
  local_models?: string[];
}

// Tab-Typen
export type ChatTab = 'mistral' | 'rag';
