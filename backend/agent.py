"""
Agno agent setup with OpenAI integration and session management.
Provides streaming chat capabilities with document knowledge integration.
"""

import asyncio
import logging
from typing import AsyncGenerator, Optional

from agno import Agent, Session
from agno.llm.openai import OpenAIChat
from agno.knowledge.document import DocumentKnowledgeBase
from pydantic import BaseModel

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
    RAG agent using Agno for orchestration and OpenAI for generation.
    
    Design decision: Thin wrapper around Agno to provide type-safe interfaces
    while leveraging Agno's session/history management. The knowledge base
    integration uses Agno's built-in DocumentKnowledgeBase for simplicity.
    """
    
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = "") -> None:
        """Initialize the agent with OpenAI configuration."""
        self.model = model
        self.llm = OpenAIChat(
            model=model,
            api_key=api_key,
            stream=True,  # Enable streaming for all responses
        )
        
        # Document knowledge base for RAG functionality
        self.knowledge_base = DocumentKnowledgeBase()
        
        # Agent configuration with system prompt
        self.agent = Agent(
            name="DocumentQA",
            llm=self.llm,
            knowledge_base=self.knowledge_base,
            instructions=[
                "You are a helpful document Q&A assistant.",
                "When users ask questions, search the knowledge base for relevant information.",
                "If you find relevant document content, cite it in your response.",
                "If no relevant information is found, say so clearly.",
                "Be concise but thorough in your answers.",
                "Always maintain conversation context from the session history."
            ],
            show_tool_calls=True,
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
            session: Session = self.agent.get_session(session_id)
            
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


def init_agent(model: str, api_key: str) -> DocumentQAAgent:
    """Initialize the global agent instance."""
    global agent
    agent = DocumentQAAgent(model=model, api_key=api_key)
    logger.info("Global agent initialized")
    return agent