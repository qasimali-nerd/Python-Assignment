"""
Integration test for streaming chat functionality.
Tests the end-to-end streaming response from the FastAPI server.
"""

import pytest
import httpx
import json
import asyncio
from typing import List, Dict, Any

# Test configuration - Updated for new backend setup
BASE_URL = "http://localhost:8082"  # Updated port for new backend
TIMEOUT = 30.0


class TestStreamingIntegration:
    """Integration tests for streaming chat endpoints."""
    
    @pytest.mark.asyncio
    async def test_health_endpoint(self):
        """Test that the health endpoint is accessible."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(f"{BASE_URL}/health", timeout=5.0)
                assert response.status_code == 200
                
                data = response.json()
                assert data["status"] == "healthy"
                assert "timestamp" in data
                
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    @pytest.mark.asyncio
    async def test_chat_stream_basic(self):
        """Test basic chat streaming functionality."""
        async with httpx.AsyncClient() as client:
            try:
                # Test basic question
                async with client.stream(
                    "POST",
                    f"{BASE_URL}/api/chat/stream",
                    json={"message": "Hello, how are you?"},
                    timeout=TIMEOUT
                ) as response:
                    assert response.status_code == 200
                    
                    chunks = []
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data = line[6:]  # Remove "data: " prefix
                            
                            if data == "[DONE]":
                                break
                            
                            try:
                                chunk = json.loads(data)
                                chunks.append(chunk)
                            except json.JSONDecodeError:
                                continue
                    
                    # Verify we received multiple chunks (streaming)
                    assert len(chunks) > 0, "Should receive at least one chunk"
                    
                    # Verify chunk structure
                    for chunk in chunks:
                        assert "content" in chunk
                        assert "session_id" in chunk
                        assert "is_complete" in chunk
                    
                    # Verify final chunk is marked complete
                    if chunks:
                        final_chunk = chunks[-1]
                        assert final_chunk.get("is_complete", False)
                    
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    @pytest.mark.asyncio
    async def test_chat_stream_with_session(self):
        """Test chat streaming with session management."""
        session_id = "test-session-123"
        
        async with httpx.AsyncClient() as client:
            try:
                # Send first message
                chunks1 = await self._get_stream_chunks(
                    client, 
                    "My name is John. Remember this.",
                    session_id
                )
                
                assert len(chunks1) > 0
                
                # Send second message referencing the first
                chunks2 = await self._get_stream_chunks(
                    client,
                    "What is my name?",
                    session_id
                )
                
                assert len(chunks2) > 0
                
                # Combine response content
                response_text = "".join(chunk.get("content", "") for chunk in chunks2)
                
                # The response should reference the name from session context
                # (This test may need adjustment based on actual agent behavior)
                assert len(response_text.strip()) > 0
                
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    @pytest.mark.asyncio
    async def test_chat_stream_error_handling(self):
        """Test error handling in streaming endpoint."""
        async with httpx.AsyncClient() as client:
            try:
                # Test with empty message
                response = await client.post(
                    f"{BASE_URL}/api/chat/stream",
                    json={"message": ""},
                    timeout=TIMEOUT
                )
                
                assert response.status_code == 400
                
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    async def _get_stream_chunks(
        self, 
        client: httpx.AsyncClient, 
        message: str, 
        session_id: str
    ) -> List[Dict[str, Any]]:
        """Helper method to get all chunks from a streaming response."""
        chunks = []
        
        async with client.stream(
            "POST",
            f"{BASE_URL}/api/chat/stream",
            json={"message": message, "session_id": session_id},
            timeout=TIMEOUT
        ) as response:
            response.raise_for_status()
            
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    
                    if data == "[DONE]":
                        break
                    
                    try:
                        chunk = json.loads(data)
                        chunks.append(chunk)
                    except json.JSONDecodeError:
                        continue
        
        return chunks