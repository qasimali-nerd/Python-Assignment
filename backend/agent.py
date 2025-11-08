"""
Document QA agent with Gemini integration and custom RAG implementation.
Provides streaming chat capabilities with document knowledge integration.
"""

import asyncio
import logging
import os
from typing import AsyncGenerator, Optional

from pydantic import BaseModel

from gemini_llm import GeminiChat
from document_processor import DocumentProcessor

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
    RAG agent using custom document processing and Gemini for generation.
    
    Simplified approach that uses lightweight document chunking with embeddings
    and vector similarity search for better document retrieval.
    """
    
    def __init__(
        self, 
        model: str = "gemini-2.5-pro",
        project_id: str = "aiml-365220",
        credentials_path: Optional[str] = None
    ) -> None:
        """Initialize the agent with Gemini and document processor."""
        self.model = model
        self.project_id = project_id
        
        # Initialize Gemini LLM
        self.llm = GeminiChat(
            model=model,
            project_id=project_id,
            credentials_path=credentials_path or "google-service-account.json"
        )
        
        # Custom document processor for RAG functionality
        self.doc_processor = DocumentProcessor()
        
        # System prompt for the agent
        self.system_prompt = """You are a helpful document Q&A assistant. 
When users ask questions, I will provide you with relevant document content if available.
If relevant information is provided from documents, cite it in your response.
If no relevant information is found, say so clearly.
Be concise but thorough in your answers.
Always be helpful and informative."""
        
        logger.info(f"Initialized DocumentQA agent with model: {model}")
        logger.info(f"Document storage stats: {self.doc_processor.get_document_stats()}")
    
    async def add_document(
        self, 
        content: str, 
        filename: str,
        session_id: Optional[str] = None
    ) -> None:
        """
        Add document content to the knowledge base.
        
        Uses custom document chunking and embedding storage for better
        retrieval compared to the previous Agno approach.
        """
        try:
            metadata = {
                "session_id": session_id or "default",
                "content_length": len(content)
            }
            
            chunk_count = await self.doc_processor.add_document(
                content=content,
                filename=filename,
                metadata=metadata
            )
            
            logger.info(f"Added document: {filename} ({len(content)} chars, {chunk_count} chunks)")
            
        except Exception as e:
            logger.error(f"Failed to add document {filename}: {e}")
            raise
    
    async def chat_stream(
        self, 
        message: ChatMessage
    ) -> AsyncGenerator[ChatResponse, None]:
        """
        Stream chat responses using custom RAG implementation.
        
        Uses document processor to search for relevant content and
        includes it in the prompt for better context-aware responses.
        """
        session_id = message.session_id or "default"
        
        try:
            # Search for relevant document content
            logger.info(f"Searching for relevant content for query: {message.content}")
            search_results = await self.doc_processor.search(
                query=message.content,
                top_k=3,
                similarity_threshold=0.3
            )
            
            # Build context from search results
            context_parts = []
            if search_results:
                logger.info(f"Found {len(search_results)} relevant chunks")
                context_parts.append("Based on the following information from the documents:\n")
                
                for chunk, similarity in search_results:
                    context_parts.append(f"From {chunk.filename} (similarity: {similarity:.2f}):")
                    context_parts.append(f"{chunk.text}\n")
                
                context_parts.append(f"Question: {message.content}")
                context_parts.append("Please answer based on the document information above. If the documents contain relevant information, cite them in your response.")
            else:
                logger.info("No relevant document content found")
                context_parts.append(f"No relevant document information was found for this question.")
                context_parts.append(f"Question: {message.content}")
                context_parts.append("Please provide a general answer if possible, but note that no specific document information is available.")
            
            # Combine system prompt and context
            enhanced_prompt = "\n".join(context_parts)
            
            # Prepare messages for Gemini
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": enhanced_prompt}
            ]
            
            # Get response from Gemini
            logger.info("Getting response from Gemini...")
            full_response = await asyncio.to_thread(
                self.llm.response,
                messages
            )
            
            # Ensure we have a valid string response
            if isinstance(full_response, str):
                response_text = full_response
            elif hasattr(full_response, 'content'):
                response_text = full_response.content
            elif hasattr(full_response, 'text'):
                response_text = full_response.text
            else:
                response_text = str(full_response)
            
            # Handle empty responses
            if not response_text or response_text.strip() == "":
                response_text = "I apologize, but I couldn't generate a proper response. Please try rephrasing your question."
            
            logger.info(f"Generated response: {len(response_text)} characters")
            
            # Simulate streaming by chunking the response
            words = response_text.split()
            current_chunk = ""
            
            for i, word in enumerate(words):
                current_chunk += word + " "
                
                # Send chunks every 4 words to simulate streaming
                if (i + 1) % 4 == 0 or i == len(words) - 1:
                    yield ChatResponse(
                        content=current_chunk,
                        session_id=session_id,
                        is_complete=False
                    )
                    current_chunk = ""
                    
                    # Small delay to make streaming visible
                    await asyncio.sleep(0.1)
            
            # Final response with complete flag
            yield ChatResponse(
                content="",
                session_id=session_id, 
                is_complete=True
            )
            
            logger.info(f"Completed chat response for session {session_id}")
            
        except Exception as e:
            logger.error(f"Chat stream error for session {session_id}: {e}")
            # Yield error response
            yield ChatResponse(
                content=f"I encountered an error while processing your question: {str(e)}",
                session_id=session_id,
                is_complete=True
            )
    
    def get_session_history(self, session_id: str) -> list[dict]:
        """
        Get conversation history for a session.
        
        Simple implementation - for now returns empty list.
        Could be extended with proper session storage.
        """
        logger.info(f"Session history requested for: {session_id}")
        return []
    
    def clear_session(self, session_id: str) -> None:
        """Clear session history and context."""
        logger.info(f"Session clear requested for: {session_id}")
    
    def get_document_stats(self) -> dict:
        """Get statistics about stored documents."""
        return self.doc_processor.get_document_stats()
    
    def clear_document(self, filename: str) -> int:
        """Remove a specific document from the knowledge base."""
        return self.doc_processor.clear_document(filename)
    
    def clear_all_documents(self) -> int:
        """Clear all documents from the knowledge base."""
        return self.doc_processor.clear_all()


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