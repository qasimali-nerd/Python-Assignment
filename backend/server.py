"""
FastAPI server with streaming chat and document upload endpoints.
Provides async, non-blocking API for the RAG chatbot.
"""

import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from agent import ChatMessage, get_agent, init_agent
from pdf_loader import DocumentParseError, load_pdf

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# FastAPI app configuration
app = FastAPI(
    title="RAG Document QA Chatbot",
    description="Streaming chatbot with document upload and parsing",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str
    session_id: str | None = None


class ChatChunk(BaseModel):
    """Individual chunk in streaming response."""
    content: str
    session_id: str
    is_complete: bool = False


class UploadResponse(BaseModel):
    """Response model for document upload."""
    success: bool
    filename: str
    message: str
    metadata: dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str


@app.on_event("startup")
async def startup_event():
    """Initialize the agent on startup."""
    try:
        # Get configuration from environment or use defaults
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
        project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "aiml-365220")
        credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "google-service-account.json")
        
        # Initialize global agent with Gemini
        init_agent(
            model=model,
            project_id=project_id, 
            credentials_path=credentials_path
        )
        
        logger.info("FastAPI server initialized with Gemini model: %s", model)
        
    except Exception:
        logger.exception("Failed to initialize server")
        raise


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(tz=timezone.utc).isoformat()
    )


@app.post("/api/chat/stream")
async def stream_chat(request: ChatRequest):
    """
    Stream chat responses from the agent.
    
    Provides token-by-token streaming using Server-Sent Events format.
    Non-blocking implementation that maintains session context.
    """
    try:
        agent = get_agent()
        message = ChatMessage(
            content=request.message.strip(),
            session_id=request.session_id
        )
        
        if not message.content:
            raise HTTPException(
                status_code=400,
                detail="Message content cannot be empty"
            )
        
        async def generate_stream():
            """Generate streaming response chunks."""
            try:
                async for response in agent.chat_stream(message):
                    chunk = ChatChunk(
                        content=response.content,
                        session_id=response.session_id,
                        is_complete=response.is_complete
                    )
                    
                    # Format as Server-Sent Events
                    chunk_json = chunk.model_dump_json()
                    yield f"data: {chunk_json}\n\n"
                
                # Send completion signal
                yield "data: [DONE]\n\n"
                
            except Exception as e:
                logger.exception("Stream generation error")
                error_chunk = ChatChunk(
                    content=f"Error: {e!s}",
                    session_id=message.session_id or "default",
                    is_complete=True
                )
                yield f"data: {error_chunk.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception:
        logger.exception("Chat stream error")
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )


@app.post("/api/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    session_id: str | None = Form(None)
):
    """
    Upload and process PDF documents.
    
    Validates file format, extracts text, and adds to agent's knowledge base.
    Returns metadata about the processed document.
    """
    try:
        # Validate file type
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported"
            )
        
        # Read file content
        file_content = await file.read()
        
        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )
        
        # Process the PDF
        try:
            text, metadata = await load_pdf(file_content, file.filename)
        except DocumentParseError as e:
            raise HTTPException(
                status_code=400,
                detail=f"PDF processing failed: {e!s}"
            ) from e
        
        # Add to agent's knowledge base
        agent = get_agent()
        await agent.add_document(
            content=text,
            filename=file.filename,
            session_id=session_id
        )
        
        response_metadata = {
            "filename": metadata.filename,
            "page_count": metadata.page_count,
            "text_length": metadata.text_length,
            "file_size": metadata.file_size,
        }
        
        logger.info(
            "Document uploaded successfully: %s (%d pages)",
            file.filename,
            metadata.page_count
        )
        
        return UploadResponse(
            success=True,
            filename=file.filename,
            message=f"Document processed: {metadata.page_count} pages extracted",
            metadata=response_metadata
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception:
        logger.exception("Document upload error")
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )


@app.get("/api/sessions/{session_id}/history")
async def get_session_history(session_id: str):
    """Get conversation history for a session."""
    try:
        agent = get_agent()
        history = agent.get_session_history(session_id)
        
        return JSONResponse({
            "session_id": session_id,
            "history": history
        })
        
    except Exception:
        logger.exception("Failed to get session history")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve session history"
        )


@app.delete("/api/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear session history and context."""
    try:
        agent = get_agent()
        agent.clear_session(session_id)
        
        return JSONResponse({
            "success": True,
            "message": f"Session {session_id} cleared"
        })
        
    except Exception:
        logger.exception("Failed to clear session")
        raise HTTPException(
            status_code=500,
            detail="Failed to clear session"
        )


if __name__ == "__main__":
    # Development server configuration
    host = os.getenv("HOST", "localhost")
    port = int(os.getenv("PORT", "8000"))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    
    logger.info("Starting FastAPI server on %s:%d", host, port)
    
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )