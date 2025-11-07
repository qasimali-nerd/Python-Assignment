"""
Agno agent setup with Gemini integration and session management.
Provides streaming chat capabilities with document knowledge integration.
"""

import asyncio
import logging
import os
from typing import AsyncGenerator, Optional

from agno.agent.agent import Agent
from agno.session.agent import AgentSession
from agno.knowledge import Knowledge
from pydantic import BaseModel

from .gemini_llm import GeminiChat

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    """Structured chat message with metadata."""
    content: str
    role: str = "user"
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    """Structured chat response with metadata."""
    content: str
    session_id: str
    is_complete: bool = False


class DocumentQAAgent:
    """
    RAG agent using Agno for orchestration and Gemini for generation.
    
    Design decision: Thin wrapper around Agno to provide type-safe interfaces
    while leveraging Agno's session/history management. The knowledge base
    integration uses Agno's built-in DocumentKnowledgeBase for simplicity.
    """
    
    def __init__(
        self, 
        model: str = "gemini-2.5-pro",
        project_id: str = "aiml-365220",
        credentials_path: Optional[str] = None
    ) -> None:
        """Initialize the agent with Gemini configuration."""
        self.model = model
        self.project_id = project_id
        
        # Initialize Gemini LLM
        self.llm = GeminiChat(
            model=model,
            project_id=project_id,
            credentials_path=credentials_path or "google-service-account.json"
        )
        
        # Document knowledge base for RAG functionality
        self.knowledge_base = Knowledge()
        
        # Agent configuration with system prompt
        self.agent = Agent(
            name="DocumentQA",
            model=self.llm,  # Use model instead of llm
            knowledge=self.knowledge_base,  # Use knowledge instead of knowledge_base
            instructions=[
                "You are a helpful document Q&A assistant.",
                "When users ask questions, search the knowledge base for relevant information.",
                "If you find relevant document content, cite it in your response.",
                "If no relevant information is found, say so clearly.",
                "Be concise but thorough in your answers.",
                "Always maintain conversation context from the session history."
            ],
            markdown=True,
        )
        
        logger.info(f"Initialized DocumentQA agent with model: {model}")
    
    async def add_document(
        self, 
        content: str, 
        filename: str,
        session_id: Optional[str] = None
    ) -> None:
        """
        Add document content to the knowledge base.
        
        Uses Agno's built-in document knowledge integration rather than
        implementing custom vector storage. For production, this could
        be extended to use persistent storage.
        """
        try:
            # Create document metadata
            document_metadata = {
                "filename": filename,
                "session_id": session_id or "default",
                "content_length": len(content)
            }
            
            # Add to knowledge base - Agno handles chunking and indexing
            await asyncio.to_thread(
                self.knowledge_base.add_document,
                content=content,
                metadata=document_metadata
            )
            
            logger.info(f"Added document: {filename} ({len(content)} chars)")
            
        except Exception as e:
            logger.error(f"Failed to add document {filename}: {e}")
            raise
    
    async def chat_stream(
        self, 
        message: ChatMessage
    ) -> AsyncGenerator[ChatResponse, None]:
        """
        Stream chat responses using Agno session management.
        
        Leverages Agno's built-in session/history features rather than
        implementing custom conversation memory. Each session maintains
        its own context and document access.
        """
        session_id = message.session_id or "default"
        
        try:
            # Get or create session - Agno handles session persistence
            session: AgentSession = self.agent.get_session(session_id)
            
            # Stream the response using Agno's streaming capabilities
            response_content = ""
            
            async for chunk in session.chat_stream(message.content):
                if chunk.content:
                    response_content += chunk.content
                    
                    # Yield incremental response
                    yield ChatResponse(
                        content=chunk.content,
                        session_id=session_id,
                        is_complete=False
                    )
            
            # Final response with complete flag
            yield ChatResponse(
                content="",
                session_id=session_id, 
                is_complete=True
            )
            
            logger.info(
                f"Completed chat response for session {session_id}: "
                f"{len(response_content)} chars"
            )
            
        except Exception as e:
            logger.error(f"Chat stream error for session {session_id}: {e}")
            # Yield error response
            yield ChatResponse(
                content=f"Error: {str(e)}",
                session_id=session_id,
                is_complete=True
            )
    
    def get_session_history(self, session_id: str) -> list[dict]:
        """
        Get conversation history for a session.
        
        Uses Agno's session management to retrieve conversation context.
        """
        try:
            session = self.agent.get_session(session_id)
            return session.history or []
        except Exception as e:
            logger.error(f"Failed to get session history: {e}")
            return []
    
    def clear_session(self, session_id: str) -> None:
        """Clear session history and context."""
        try:
            session = self.agent.get_session(session_id)
            session.clear()
            logger.info(f"Cleared session: {session_id}")
        except Exception as e:
            logger.error(f"Failed to clear session {session_id}: {e}")


# Global agent instance - initialized in server.py
agent: Optional[DocumentQAAgent] = None


def get_agent() -> DocumentQAAgent:
    """Get the global agent instance."""
    if agent is None:
        raise RuntimeError("Agent not initialized. Call init_agent() first.")
    return agent


def init_agent(
    model: str = "gemini-2.5-pro", 
    project_id: str = "aiml-365220",
    credentials_path: Optional[str] = None
) -> DocumentQAAgent:
    """Initialize the global agent instance with Gemini."""
    global agent
    agent = DocumentQAAgent(
        model=model, 
        project_id=project_id,
        credentials_path=credentials_path
    )
    logger.info(f"Global agent initialized with Gemini model: {model}")
    return agent