import React from 'react';
import { ChatTab } from '../types';

interface TabNavigationProps {
  activeTab: ChatTab;
  onTabChange: (tab: ChatTab) => void;
}

const TabNavigation: React.FC<TabNavigationProps> = ({ activeTab, onTabChange }) => {
  return (
    <nav className="tab-navigation">
      <button
        className={`tab-button ${activeTab === 'mistral' ? 'active' : ''}`}
        onClick={() => onTabChange('mistral')}
      >
        Mistral API Chat
      </button>
      <button
        className={`tab-button ${activeTab === 'rag' ? 'active' : ''}`}
        onClick={() => onTabChange('rag')}
      >
        Lokale RAG Chat
      </button>
    </nav>
  );
};

export default TabNavigation;
