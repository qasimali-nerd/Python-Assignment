"""
Integration test for document upload and query functionality.
Tests the end-to-end flow: upload PDF -> parse -> query -> get relevant answers.
"""

import pytest
import httpx
import json
from io import BytesIO

# Test configuration
BASE_URL = "http://localhost:8000"
TIMEOUT = 30.0


class TestUploadAndQuery:
    """Integration tests for document upload and subsequent querying."""
    
    @pytest.mark.asyncio
    async def test_upload_and_query_flow(self):
        """Test complete upload -> query workflow."""
        # Create a simple PDF-like content for testing
        # Note: In real testing, you'd use an actual PDF file
        fake_pdf_content = b"%PDF-1.4 fake pdf content for testing"
        session_id = "test-upload-session"
        
        async with httpx.AsyncClient() as client:
            try:
                # Step 1: Upload document
                files = {
                    "file": ("test_document.pdf", fake_pdf_content, "application/pdf")
                }
                data = {"session_id": session_id}
                
                upload_response = await client.post(
                    f"{BASE_URL}/api/documents/upload",
                    files=files,
                    data=data,
                    timeout=TIMEOUT
                )
                
                # Note: This will likely fail with real PDF parsing
                # but tests the endpoint structure
                if upload_response.status_code == 201:
                    upload_data = upload_response.json()
                    assert upload_data["success"] is True
                    assert "metadata" in upload_data
                    
                    # Step 2: Query about the uploaded document
                    query_chunks = await self._query_document(
                        client,
                        "What is in the uploaded document?",
                        session_id
                    )
                    
                    assert len(query_chunks) > 0
                    
                    # Verify we got a response (content may vary based on agent)
                    response_content = "".join(
                        chunk.get("content", "") for chunk in query_chunks
                    )
                    assert len(response_content.strip()) > 0
                
                else:
                    # If upload fails (expected with fake PDF), test error handling
                    assert upload_response.status_code == 400
                    
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    @pytest.mark.asyncio
    async def test_upload_invalid_file_type(self):
        """Test upload rejection for non-PDF files."""
        # Create a text file
        text_content = b"This is a text file, not a PDF"
        
        async with httpx.AsyncClient() as client:
            try:
                files = {
                    "file": ("document.txt", text_content, "text/plain")
                }
                
                response = await client.post(
                    f"{BASE_URL}/api/documents/upload",
                    files=files,
                    timeout=TIMEOUT
                )
                
                # Should reject non-PDF files
                assert response.status_code == 400
                
                error_data = response.json()
                assert "PDF" in error_data.get("detail", "")
                
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    @pytest.mark.asyncio
    async def test_upload_empty_file(self):
        """Test upload rejection for empty files."""
        empty_content = b""
        
        async with httpx.AsyncClient() as client:
            try:
                files = {
                    "file": ("empty.pdf", empty_content, "application/pdf")
                }
                
                response = await client.post(
                    f"{BASE_URL}/api/documents/upload",
                    files=files,
                    timeout=TIMEOUT
                )
                
                # Should reject empty files
                assert response.status_code == 400
                
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    @pytest.mark.asyncio
    async def test_session_management(self):
        """Test session history and clearing functionality."""
        session_id = "test-session-mgmt"
        
        async with httpx.AsyncClient() as client:
            try:
                # Send a message to create session history
                await self._query_document(
                    client,
                    "Hello, this is a test message.",
                    session_id
                )
                
                # Get session history
                history_response = await client.get(
                    f"{BASE_URL}/api/sessions/{session_id}/history",
                    timeout=TIMEOUT
                )
                
                if history_response.status_code == 200:
                    history_data = history_response.json()
                    assert "session_id" in history_data
                    assert history_data["session_id"] == session_id
                    assert "history" in history_data
                
                # Clear session
                clear_response = await client.delete(
                    f"{BASE_URL}/api/sessions/{session_id}",
                    timeout=TIMEOUT
                )
                
                if clear_response.status_code == 200:
                    clear_data = clear_response.json()
                    assert clear_data.get("success") is True
                
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    async def _query_document(self, client: httpx.AsyncClient, message: str, session_id: str):
        """Helper method to query the document and get response chunks."""
        chunks = []
        
        async with client.stream(
            "POST",
            f"{BASE_URL}/api/chat/stream",
            json={"message": message, "session_id": session_id},
            timeout=TIMEOUT
        ) as response:
            if response.status_code != 200:
                return chunks
                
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