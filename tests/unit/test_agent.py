"""
Unit tests for the agent module.
Tests agent initialization, configuration, and basic functionality.
"""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import tempfile
import os

from backend.agent import DocumentQAAgent, init_agent, get_agent, ChatMessage, ChatResponse


class TestDocumentQAAgent:
    """Test cases for DocumentQAAgent class."""
    
    def test_agent_initialization(self):
        """Test agent initializes with correct configuration."""
        with patch("backend.agent.GeminiChat") as mock_llm, \
             patch("backend.agent.DocumentProcessor") as mock_processor:
            
            agent = DocumentQAAgent(
                model="gemini-2.5-pro", 
                project_id="test-project",
                credentials_path="test-creds.json"
            )
            
            # Verify components are initialized
            mock_llm.assert_called_once_with(
                model="gemini-2.5-pro",
                project_id="test-project", 
                credentials_path="test-creds.json"
            )
            mock_processor.assert_called_once()
            
            assert agent.model == "gemini-2.5-pro"
            assert agent.project_id == "test-project"
    
    @pytest.mark.asyncio
    async def test_add_document(self):
        """Test document addition to knowledge base."""
        with patch("backend.agent.GeminiChat"), \
             patch("backend.agent.DocumentProcessor") as mock_processor_class:
            
            # Setup mock processor
            mock_processor = AsyncMock()
            mock_processor.add_document.return_value = 5  # 5 chunks created
            mock_processor_class.return_value = mock_processor
            
            agent = DocumentQAAgent()
            
            await agent.add_document(
                content="Test content for document processing",
                filename="test.pdf",
                session_id="test-session"
            )
            
            # Verify document was added to processor
            mock_processor.add_document.assert_called_once_with(
                content="Test content for document processing",
                filename="test.pdf",
                metadata={"session_id": "test-session", "content_length": 37}
            )
    
    @pytest.mark.asyncio
    async def test_chat_stream_with_document_context(self):
        """Test chat streaming with document context."""
        with patch("backend.agent.GeminiChat") as mock_llm_class, \
             patch("backend.agent.DocumentProcessor") as mock_processor_class:
            
            # Setup mock LLM
            mock_llm = MagicMock()
            mock_llm.response = AsyncMock(return_value="Based on the employee handbook, you get 12 casual leave days per year.")
            mock_llm_class.return_value = mock_llm
            
            # Setup mock processor with search results
            mock_processor = AsyncMock()
            mock_chunk = MagicMock()
            mock_chunk.text = "Employees get 12 casual leave days per year"
            mock_chunk.filename = "employee_handbook.pdf"
            mock_processor.search.return_value = [(mock_chunk, 0.85)]
            mock_processor_class.return_value = mock_processor
            
            agent = DocumentQAAgent()
            
            message = ChatMessage(content="How many leave days do I get?", session_id="test-session")
            
            # Collect streaming responses
            responses = []
            async for response in agent.chat_stream(message):
                responses.append(response)
            
            # Verify search was performed
            mock_processor.search.assert_called_once_with(
                query="How many leave days do I get?",
                top_k=3,
                similarity_threshold=0.3
            )
            
            # Verify LLM was called with context
            mock_llm.response.assert_called_once()
            call_args = mock_llm.response.call_args[0][0]
            assert len(call_args) == 2  # system and user messages
            assert "employee_handbook.pdf" in call_args[1]["content"]
            
            # Verify responses
            assert len(responses) > 0
            assert responses[-1].is_complete == True
    
    @pytest.mark.asyncio
    async def test_chat_stream_no_document_context(self):
        """Test chat streaming when no relevant documents found."""
        with patch("backend.agent.GeminiChat") as mock_llm_class, \
             patch("backend.agent.DocumentProcessor") as mock_processor_class:
            
            # Setup mock LLM
            mock_llm = MagicMock()
            mock_llm.response = AsyncMock(return_value="I don't have specific information about that topic.")
            mock_llm_class.return_value = mock_llm
            
            # Setup mock processor with no search results
            mock_processor = AsyncMock()
            mock_processor.search.return_value = []  # No relevant documents
            mock_processor_class.return_value = mock_processor
            
            agent = DocumentQAAgent()
            
            message = ChatMessage(content="What is the weather today?", session_id="test-session")
            
            # Collect streaming responses
            responses = []
            async for response in agent.chat_stream(message):
                responses.append(response)
            
            # Verify search was performed
            mock_processor.search.assert_called_once()
            
            # Verify LLM was called with generic prompt
            mock_llm.response.assert_called_once()
            call_args = mock_llm.response.call_args[0][0]
            assert "No relevant document information was found" in call_args[1]["content"]
    
    def test_get_session_history(self):
        """Test session history retrieval."""
        with patch("backend.agent.GeminiChat"), \
             patch("backend.agent.DocumentProcessor"):
            
            agent = DocumentQAAgent()
            history = agent.get_session_history("test-session")
            
            # Currently returns empty list
            assert history == []
    
    def test_clear_session(self):
        """Test session clearing functionality."""
        with patch("backend.agent.GeminiChat"), \
             patch("backend.agent.DocumentProcessor"):
            
            agent = DocumentQAAgent()
            # Should not raise error (currently just logs)
            agent.clear_session("test-session")
    
    def test_get_document_stats(self):
        """Test document statistics retrieval."""
        with patch("backend.agent.GeminiChat"), \
             patch("backend.agent.DocumentProcessor") as mock_processor_class:
            
            # Setup mock processor
            mock_processor = MagicMock()
            mock_processor.get_document_stats.return_value = {"test.pdf": 5}
            mock_processor_class.return_value = mock_processor
            
            agent = DocumentQAAgent()
            stats = agent.get_document_stats()
            
            assert stats == {"test.pdf": 5}
            mock_processor.get_document_stats.assert_called_once()
    
    def test_clear_document(self):
        """Test clearing specific document."""
        with patch("backend.agent.GeminiChat"), \
             patch("backend.agent.DocumentProcessor") as mock_processor_class:
            
            # Setup mock processor
            mock_processor = MagicMock()
            mock_processor.clear_document.return_value = 5  # 5 chunks removed
            mock_processor_class.return_value = mock_processor
            
            agent = DocumentQAAgent()
            removed_count = agent.clear_document("test.pdf")
            
            assert removed_count == 5
            mock_processor.clear_document.assert_called_once_with("test.pdf")


class TestGlobalAgentManagement:
    """Test cases for global agent management functions."""
    
    def test_init_agent(self):
        """Test global agent initialization."""
        with patch("backend.agent.DocumentQAAgent") as mock_agent_class:
            mock_agent = MagicMock()
            mock_agent_class.return_value = mock_agent
            
            result = init_agent(
                model="gemini-2.5-pro", 
                project_id="test-project",
                credentials_path="test-creds.json"
            )
            
            mock_agent_class.assert_called_once_with(
                model="gemini-2.5-pro",
                project_id="test-project", 
                credentials_path="test-creds.json"
            )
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


class TestChatResponse:
    """Test cases for ChatResponse model."""
    
    def test_chat_response_creation(self):
        """Test ChatResponse model validation."""
        response = ChatResponse(
            content="Hello response",
            session_id="test-session",
            is_complete=True
        )
        
        assert response.content == "Hello response"
        assert response.session_id == "test-session"
        assert response.is_complete == True
    
    def test_chat_response_defaults(self):
        """Test ChatResponse default values."""
        response = ChatResponse(
            content="Test response",
            session_id="test-session"
        )
        
        assert response.content == "Test response"
        assert response.session_id == "test-session"
        assert response.is_complete == False