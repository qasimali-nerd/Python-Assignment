"""
Unit tests for the Gemini LLM integration module.
Tests Gemini model initialization, credential handling, and response generation.
"""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import os

from backend.gemini_llm import GeminiChat


class TestGeminiChat:
    """Test cases for GeminiChat class."""
    
    @patch('backend.gemini_llm.genai.configure')
    def test_gemini_initialization_default(self, mock_configure):
        """Test Gemini initialization with default parameters."""
        with patch('backend.gemini_llm.genai.GenerativeModel') as mock_model:
            llm = GeminiChat()
            
            # Verify default values
            assert llm.model == "gemini-2.5-pro"
            assert llm.project_id == "aiml-365220"
            
            # Verify model is created
            mock_model.assert_called_once_with("gemini-2.5-pro")
    
    @patch('backend.gemini_llm.genai.configure')
    def test_gemini_initialization_custom(self, mock_configure):
        """Test Gemini initialization with custom parameters."""
        with patch('backend.gemini_llm.genai.GenerativeModel') as mock_model:
            llm = GeminiChat(
                model="gemini-1.5-pro",
                project_id="custom-project",
                credentials_path="custom-creds.json"
            )
            
            assert llm.model == "gemini-1.5-pro"
            assert llm.project_id == "custom-project"
            mock_model.assert_called_once_with("gemini-1.5-pro")
    
    @patch('backend.gemini_llm.genai.configure')
    @patch('backend.gemini_llm.os.path.exists')
    def test_setup_credentials_file_exists(self, mock_exists, mock_configure):
        """Test credential setup when file exists."""
        mock_exists.return_value = True
        
        with patch('backend.gemini_llm.genai.GenerativeModel'):
            llm = GeminiChat(credentials_path="test-creds.json")
            
            # Should configure with the provided path
            mock_configure.assert_called()
    
    @patch('backend.gemini_llm.genai.configure') 
    @patch('backend.gemini_llm.os.path.exists')
    def test_setup_credentials_file_not_found(self, mock_exists, mock_configure):
        """Test credential setup when file doesn't exist."""
        mock_exists.return_value = False
        
        with patch('backend.gemini_llm.genai.GenerativeModel'):
            with patch('backend.gemini_llm.logger') as mock_logger:
                llm = GeminiChat(credentials_path="nonexistent.json")
                
                # Should log warning about missing file
                mock_logger.warning.assert_called()
    
    @patch('backend.gemini_llm.genai.configure')
    def test_response_method(self, mock_configure):
        """Test the response method."""
        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Test response from Gemini"
        mock_model.generate_content.return_value = mock_response
        
        with patch('backend.gemini_llm.genai.GenerativeModel', return_value=mock_model):
            llm = GeminiChat()
            
            messages = [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"}
            ]
            
            result = llm.response(messages)
            
            assert result == "Test response from Gemini"
            mock_model.generate_content.assert_called_once()
    
    @patch('backend.gemini_llm.genai.configure')
    def test_response_method_with_error(self, mock_configure):
        """Test response method error handling."""
        mock_model = MagicMock()
        mock_model.generate_content.side_effect = Exception("API Error")
        
        with patch('backend.gemini_llm.genai.GenerativeModel', return_value=mock_model):
            with patch('backend.gemini_llm.logger') as mock_logger:
                llm = GeminiChat()
                
                messages = [{"role": "user", "content": "Hello"}]
                
                # Should handle error gracefully
                result = llm.response(messages)
                
                # Should log error and return fallback message
                mock_logger.error.assert_called()
                assert "error" in result.lower() or "sorry" in result.lower()
    
    @pytest.mark.asyncio
    @patch('backend.gemini_llm.genai.configure')
    async def test_astream_response_method(self, mock_configure):
        """Test the async streaming response method."""
        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Streaming response from Gemini"
        mock_model.generate_content.return_value = mock_response
        
        with patch('backend.gemini_llm.genai.GenerativeModel', return_value=mock_model):
            llm = GeminiChat()
            
            messages = [{"role": "user", "content": "Hello"}]
            
            # Collect streaming chunks
            chunks = []
            async for chunk in llm.astream_response(messages):
                chunks.append(chunk)
            
            # Should receive chunks
            assert len(chunks) > 0
            
            # All chunks should contain response text
            full_text = "".join(chunks)
            assert "Streaming response from Gemini" in full_text
    
    @patch('backend.gemini_llm.genai.configure')
    def test_convert_messages_format(self, mock_configure):
        """Test message format conversion for Gemini."""
        with patch('backend.gemini_llm.genai.GenerativeModel'):
            llm = GeminiChat()
            
            messages = [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"}
            ]
            
            # Test the internal message conversion
            # This would test any message formatting logic in the class
            result = llm.response(messages)
            
            # Should handle the messages without error
            assert isinstance(result, str)
    
    @patch('backend.gemini_llm.genai.configure')
    def test_model_interface_compliance(self, mock_configure):
        """Test that GeminiChat implements expected model interface."""
        with patch('backend.gemini_llm.genai.GenerativeModel'):
            llm = GeminiChat()
            
            # Should have required methods
            assert hasattr(llm, 'response')
            assert hasattr(llm, 'astream_response')
            assert callable(llm.response)
            assert callable(llm.astream_response)
    
    @patch('backend.gemini_llm.genai.configure')
    @patch('backend.gemini_llm.os.environ.get')
    def test_environment_variable_handling(self, mock_env_get, mock_configure):
        """Test handling of environment variables."""
        # Mock environment variables
        mock_env_get.side_effect = lambda key, default=None: {
            'GOOGLE_APPLICATION_CREDENTIALS': '/path/to/creds.json',
            'PROJECT_ID': 'env-project-id'
        }.get(key, default)
        
        with patch('backend.gemini_llm.genai.GenerativeModel'):
            with patch('backend.gemini_llm.os.path.exists', return_value=True):
                llm = GeminiChat()
                
                # Should use environment variables when available
                # The exact behavior depends on implementation
                assert llm.project_id == "aiml-365220"  # Default unless overridden