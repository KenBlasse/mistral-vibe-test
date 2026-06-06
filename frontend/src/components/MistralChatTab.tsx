import React, { useState, useRef, useEffect } from 'react';
import ChatMessage from './ChatMessage';
import ChatInput from './ChatInput';
import { ChatMessage as ChatMessageType, MistralChatRequest } from '../types';
import { sendMistralChat } from '../api';

const MistralChatTab: React.FC = () => {
  const [messages, setMessages] = useState<ChatMessageType[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [model, setModel] = useState('mistral-tiny');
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
      // Sende Nachricht an Mistral API
      const request: MistralChatRequest = {
        messages: [...messages, userMessage],
        model,
        temperature: 0.7,
        max_tokens: 2048,
      };

      const response = await sendMistralChat(request);
      
      // Füge Assistenten-Antwort hinzu
      const assistantMessage: ChatMessageType = {
        role: 'assistant',
        content: response.content,
      };
      setMessages(prev => [...prev, assistantMessage]);
      
    } catch (error) {
      console.error('Fehler beim Senden:', error);
      const errorMessage: ChatMessageType = {
        role: 'assistant',
        content: 'Es ist ein Fehler aufgetreten. Bitte versuche es erneut.',
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleClearChat = () => {
    setMessages([]);
  };

  return (
    <div className="chat-tab">
      <div className="chat-header">
        <h2>Mistral API Chat</h2>
        <div className="chat-controls">
          <select 
            value={model} 
            onChange={(e) => setModel(e.target.value)}
            disabled={isLoading}
          >
            <option value="mistral-tiny">Mistral Tiny</option>
            <option value="mistral-small">Mistral Small</option>
            <option value="mistral-medium">Mistral Medium</option>
            <option value="mistral-large">Mistral Large</option>
          </select>
          <button onClick={handleClearChat} disabled={isLoading || messages.length === 0}>
            Chat löschen
          </button>
        </div>
      </div>

      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="empty-chat">
            <p>Starte einen Chat mit der Mistral API.</p>
            <p>Wähle ein Modell aus und beginne zu tippen.</p>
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
        placeholder="Nachricht an Mistral API..."
      />
    </div>
  );
};

export default MistralChatTab;
