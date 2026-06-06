import axios from 'axios';
import { MistralChatRequest, RAGChatRequest, ChatMessage } from './types';

// Basis-URL für API-Aufrufe
const API_BASE_URL = '/api';

// Mistral API Chat

export const sendMistralChat = async (request: MistralChatRequest): Promise<ChatMessage> => {
  try {
    const response = await axios.post(`${API_BASE_URL}/mistral/chat`, request);
    return response.data;
  } catch (error) {
    console.error('Fehler bei Mistral Chat:', error);
    throw error;
  }
};

// Lokale Mistral-Modelle

export const sendLocalChat = async (request: MistralChatRequest): Promise<ChatMessage> => {
  try {
    const response = await axios.post(`${API_BASE_URL}/local/chat`, request);
    return response.data;
  } catch (error) {
    console.error('Fehler bei lokalem Chat:', error);
    throw error;
  }
};

// RAG-Dokumenten-Upload

export const uploadDocument = async (file: File, documentName?: string): Promise<{ status: string; filename: string; chunks_added: number }> => {
  try {
    const formData = new FormData();
    formData.append('file', file);
    if (documentName) {
      formData.append('document_name', documentName);
    }
    
    const response = await axios.post(`${API_BASE_URL}/rag/upload`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  } catch (error) {
    console.error('Fehler beim Dokumenten-Upload:', error);
    throw error;
  }
};

// RAG-Chat

export const sendRAGChat = async (request: RAGChatRequest): Promise<{ answer: string; retrieved_chunks?: string[] }> => {
  try {
    const response = await axios.post(`${API_BASE_URL}/rag/chat`, request);
    return response.data;
  } catch (error) {
    console.error('Fehler bei RAG-Chat:', error);
    throw error;
  }
};

// RAG-Index löschen

export const clearRAGIndex = async (): Promise<{ status: string; message: string }> => {
  try {
    const response = await axios.post(`${API_BASE_URL}/rag/clear`);
    return response.data;
  } catch (error) {
    console.error('Fehler beim Löschen des RAG-Index:', error);
    throw error;
  }
};

// Health Check

export const checkHealth = async (): Promise<{ status: string; local_models?: string[] }> => {
  try {
    const response = await axios.get(`${API_BASE_URL}/health`);
    return response.data;
  } catch (error) {
    console.error('Fehler bei Health Check:', error);
    throw error;
  }
};
