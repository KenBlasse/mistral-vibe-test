import React, { useState } from 'react';
import TabNavigation from './components/TabNavigation';
import MistralChatTab from './components/MistralChatTab';
import RAGChatTab from './components/RAGChatTab';
import { ChatTab } from './types';
import './App.css';

const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ChatTab>('mistral');

  return (
    <div className="app">
      <header className="app-header">
        <h1>Mistral Chat Plattform</h1>
        <TabNavigation activeTab={activeTab} onTabChange={setActiveTab} />
      </header>

      <main className="app-main">
        {activeTab === 'mistral' && <MistralChatTab />}
        {activeTab === 'rag' && <RAGChatTab />}
      </main>

      <footer className="app-footer">
        <p>© 2024 Mistral Chat Plattform</p>
      </footer>
    </div>
  );
};

export default App;
