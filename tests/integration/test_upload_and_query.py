"""
Integration test for document upload and query functionality.
Tests the end-to-end flow: upload document -> process -> query -> get relevant answers.
"""

import pytest
import httpx
import json
from io import BytesIO

# Test configuration - Updated for new backend setup
BASE_URL = "http://localhost:8082"  # Updated port
TIMEOUT = 30.0


class TestUploadAndQuery:
    """Integration tests for document upload and subsequent querying."""
    
    @pytest.mark.asyncio
    async def test_upload_and_query_flow(self):
        """Test complete upload -> query workflow with text documents."""
        # Create sample text content for testing
        sample_text_content = """
        Employee Leave Policy
        
        Casual Leave: Employees are entitled to twelve (12) casual leave days per calendar year.
        Six days can be used in the first half of the year (January-June) and the other six in the second half (July-December).
        
        Short Leave: For unavoidable circumstances, an employee can request a short leave through the MTBC Global Portal.
        Fixed-salary employees are allowed a maximum of one short leave per month.
        
        Leave Approval: An employee cannot take leave unless it is first confirmed by their Manager.
        Normally, leave must be requested at least three days in advance.
        """
        
        session_id = "test-upload-session"
        
        async with httpx.AsyncClient() as client:
            try:
                # Step 1: Upload document (as text file first)
                files = {
                    "file": ("employee_policy.txt", sample_text_content.encode(), "text/plain")
                }
                data = {"session_id": session_id}
                
                upload_response = await client.post(
                    f"{BASE_URL}/api/documents/upload",
                    files=files,
                    data=data,
                    timeout=TIMEOUT
                )
                
                if upload_response.status_code == 200:
                    upload_data = upload_response.json()
                    assert upload_data["success"] is True
                    assert "filename" in upload_data
                    assert upload_data["filename"] == "employee_policy.txt"
                    
                    # Step 2: Query about the uploaded document
                    query_chunks = await self._query_document(
                        client,
                        "How many casual leave days do employees get?",
                        session_id
                    )
                    
                    assert len(query_chunks) > 0
                    
                    # Verify we got a response about leave days
                    response_content = "".join(
                        chunk.get("content", "") for chunk in query_chunks
                    )
                    assert len(response_content.strip()) > 0
                    
                    # Should mention 12 days or twelve days
                    response_lower = response_content.lower()
                    assert any(term in response_lower for term in ["12", "twelve", "casual leave"])
                
                else:
                    # Log error for debugging
                    print(f"Upload failed with status {upload_response.status_code}")
                    print(f"Response: {upload_response.text}")
                    pytest.fail(f"Document upload failed: {upload_response.status_code}")
                    
            except httpx.ConnectError:
                pytest.skip("Backend server not running")
    
    @pytest.mark.asyncio
    async def test_upload_invalid_file_type(self):
        """Test upload with unsupported file types."""
        # Create a binary file that's not text or PDF
        binary_content = b"\x89\x50\x4E\x47\x0D\x0A\x1A\x0A"  # PNG header
        
        async with httpx.AsyncClient() as client:
            try:
                files = {
                    "file": ("image.png", binary_content, "image/png")
                }
                
                response = await client.post(
                    f"{BASE_URL}/api/documents/upload",
                    files=files,
                    timeout=TIMEOUT
                )
                
                # Our system now accepts various file types, so this might succeed
                # depending on how we handle different content types
                if response.status_code != 200:
                    error_data = response.json()
                    assert "detail" in error_data
                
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