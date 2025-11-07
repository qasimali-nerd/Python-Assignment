"""
Unit tests for the agent module.
Tests agent initialization, configuration, and basic functionality.
"""

import pytest
from unittest.mock import patch, MagicMock

from backend.agent import DocumentQAAgent, init_agent, get_agent, ChatMessage


class TestDocumentQAAgent:
    """Test cases for DocumentQAAgent class."""
    
    def test_agent_initialization(self):
        """Test agent initializes with correct configuration."""
        with patch("backend.agent.OpenAIChat") as mock_llm, \
             patch("backend.agent.Agent") as mock_agent, \
             patch("backend.agent.DocumentKnowledgeBase") as mock_kb:
            
            agent = DocumentQAAgent(model="gpt-4", api_key="test-key")
            
            # Verify components are initialized
            mock_llm.assert_called_once()
            mock_agent.assert_called_once()
            mock_kb.assert_called_once()
            
            assert agent.model == "gpt-4"
    
    @pytest.mark.asyncio
    async def test_add_document(self):
        """Test document addition to knowledge base."""
        with patch("backend.agent.OpenAIChat"), \
             patch("backend.agent.Agent"), \
             patch("backend.agent.DocumentKnowledgeBase") as mock_kb:
            
            agent = DocumentQAAgent()
            mock_kb_instance = mock_kb.return_value
            
            await agent.add_document(
                content="Test content",
                filename="test.pdf",
                session_id="test-session"
            )
            
            # Verify document was added to knowledge base
            assert mock_kb_instance.add_document.called
    
    def test_get_session_history(self):
        """Test session history retrieval."""
        with patch("backend.agent.OpenAIChat"), \
             patch("backend.agent.Agent") as mock_agent_class, \
             patch("backend.agent.DocumentKnowledgeBase"):
            
            # Setup mock session
            mock_session = MagicMock()
            mock_session.history = [{"role": "user", "content": "test"}]
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.get_session.return_value = mock_session
            mock_agent_class.return_value = mock_agent_instance
            
            agent = DocumentQAAgent()
            history = agent.get_session_history("test-session")
            
            assert history == [{"role": "user", "content": "test"}]
    
    def test_clear_session(self):
        """Test session clearing functionality."""
        with patch("backend.agent.OpenAIChat"), \
             patch("backend.agent.Agent") as mock_agent_class, \
             patch("backend.agent.DocumentKnowledgeBase"):
            
            # Setup mock session
            mock_session = MagicMock()
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.get_session.return_value = mock_session
            mock_agent_class.return_value = mock_agent_instance
            
            agent = DocumentQAAgent()
            agent.clear_session("test-session")
            
            # Verify session was cleared
            mock_session.clear.assert_called_once()


class TestGlobalAgentManagement:
    """Test cases for global agent management functions."""
    
    def test_init_agent(self):
        """Test global agent initialization."""
        with patch("backend.agent.DocumentQAAgent") as mock_agent_class:
            mock_agent = MagicMock()
            mock_agent_class.return_value = mock_agent
            
            result = init_agent(model="gpt-4", api_key="test-key")
            
            mock_agent_class.assert_called_once_with(model="gpt-4", api_key="test-key")
            assert result == mock_agent
    
    def test_get_agent_success(self):
        """Test getting initialized agent."""
        with patch("backend.agent.agent", MagicMock()) as mock_agent:
            result = get_agent()
            assert result == mock_agent
    
    def test_get_agent_not_initialized(self):
        """Test getting agent when not initialized raises error."""
        with patch("backend.agent.agent", None):
            with pytest.raises(RuntimeError, match="Agent not initialized"):
                get_agent()


class TestChatMessage:
    """Test cases for ChatMessage model."""
    
    def test_chat_message_creation(self):
        """Test ChatMessage model validation."""
        message = ChatMessage(
            content="Hello, world!",
            role="user",
            session_id="test-session"
        )
        
        assert message.content == "Hello, world!"
        assert message.role == "user"
        assert message.session_id == "test-session"
    
    def test_chat_message_defaults(self):
        """Test ChatMessage default values."""
        message = ChatMessage(content="Test message")
        
        assert message.content == "Test message"
        assert message.role == "user"
        assert message.session_id is None