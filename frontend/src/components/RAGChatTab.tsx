import React, { useState, useRef, useEffect } from 'react';
import ChatMessage from './ChatMessage';
import ChatInput from './ChatInput';
import { ChatMessage as ChatMessageType, RAGChatRequest } from '../types';
import { sendRAGChat, uploadDocument, clearRAGIndex } from '../api';

const RAGChatTab: React.FC = () => {
  const [messages, setMessages] = useState<ChatMessageType[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [model, setModel] = useState('mistral-7b');
  const [documents, setDocuments] = useState<string[]>([]);
  const [topK, setTopK] = useState(3);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Scroll zum Ende der Nachrichten
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = async (message: string) => {
    if (isLoading) return;

    setIsLoading(true);
    
    // Füge Benutzernachricht hinzu
    const userMessage: ChatMessageType = {
      role: 'user',
      content: message,
    };
    setMessages(prev => [...prev, userMessage]);

    try {
      // Sende Nachricht an RAG-Chat
      const request: RAGChatRequest = {
        query: message,
        model,
        temperature: 0.7,
        max_tokens: 2048,
        top_k: topK,
      };

      const response = await sendRAGChat(request);
      
      // Füge Assistenten-Antwort hinzu
      const assistantMessage: ChatMessageType = {
        role: 'assistant',
        content: response.answer,
      };
      setMessages(prev => [...prev, assistantMessage]);
      
    } catch (error) {
      console.error('Fehler beim Senden:', error);
      const errorMessage: ChatMessageType = {
        role: 'assistant',
        content: 'Es ist ein Fehler aufgetreten. Bitte lade zuerst Dokumente hoch.',
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;

    const file = e.target.files[0];
    setIsUploading(true);

    try {
      const result = await uploadDocument(file);
      setDocuments(prev => [...prev, result.filename]);
      
      // Zeige Erfolgmeldung
      const successMessage: ChatMessageType = {
        role: 'system',
        content: `Dokument "${result.filename}" hochgeladen. ${result.chunks_added} Chunks hinzugefügt.`,
      };
      setMessages(prev => [...prev, successMessage]);
      
    } catch (error) {
      console.error('Fehler beim Hochladen:', error);
      const errorMessage: ChatMessageType = {
        role: 'system',
        content: `Fehler beim Hochladen von "${file.name}".`,
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsUploading(false);
      e.target.value = '';
    }
  };

  const handleClearRAG = async () => {
    try {
      await clearRAGIndex();
      setDocuments([]);
      setMessages(prev => [
        ...prev,
        { role: 'system', content: 'RAG-Index gelöscht. Alle Dokumente wurden entfernt.' }
      ]);
    } catch (error) {
      console.error('Fehler beim Löschen:', error);
      setMessages(prev => [
        ...prev,
        { role: 'system', content: 'Fehler beim Löschen des RAG-Index.' }
      ]);
    }
  };

  const handleClearChat = () => {
    setMessages([]);
  };

  return (
    <div className="chat-tab">
      <div className="chat-header">
        <h2>Lokale RAG Chat</h2>
        <div className="chat-controls">
          <select 
            value={model} 
            onChange={(e) => setModel(e.target.value)}
            disabled={isLoading}
          >
            <option value="mistral-7b">Mistral 7B</option>
          </select>
          
          <label className="file-upload-label">
            <input
              type="file"
              onChange={handleFileUpload}
              disabled={isUploading || isLoading}
              accept=".pdf,.txt,.docx"
              style={{ display: 'none' }}
            />
            {isUploading ? 'Lädt...' : 'Dokument hochladen'}
          </label>
          
          <button onClick={handleClearRAG} disabled={isLoading || documents.length === 0}>
            RAG löschen
          </button>
          <button onClick={handleClearChat} disabled={isLoading || messages.length === 0}>
            Chat löschen
          </button>
        </div>
      </div>

      {documents.length > 0 && (
        <div className="documents-info">
          <strong>Geladene Dokumente:</strong> {documents.join(', ')}
        </div>
      )}

      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="empty-chat">
            <p>Lade Firmenunterlagen (PDF, TXT, DOCX) hoch, um mit RAG zu chatten.</p>
            <p>Das lokale Mistral-Modell wird die Antworten basierend auf den Dokumenten generieren.</p>
          </div>
        ) : (
          messages.map((msg, index) => (
            <ChatMessage key={index} message={msg} />
          ))
        )}
        <div ref={messagesEndRef} />
      </div>

      <ChatInput 
        onSend={handleSend} 
        isLoading={isLoading}
        placeholder="Frage zu den Dokumenten stellen..."
      />
    </div>
  );
};

export default RAGChatTab;
