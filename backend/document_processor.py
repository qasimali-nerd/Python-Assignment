"""
Document processing and vector storage for RAG functionality.
Simple implementation using embeddings and cosine similarity.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a chunk of text from a document."""
    text: str
    filename: str
    chunk_id: str
    embedding: Optional[np.ndarray] = None
    metadata: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        # Convert numpy array to list for JSON serialization
        if self.embedding is not None:
            data['embedding'] = self.embedding.tolist()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'DocumentChunk':
        """Create from dictionary."""
        # Convert list back to numpy array
        if data.get('embedding'):
            data['embedding'] = np.array(data['embedding'])
        return cls(**data)


class DocumentProcessor:
    """
    Lightweight document processing with vector storage.
    Uses sentence-transformers for embeddings and cosine similarity for search.
    """
    
    def __init__(self, storage_dir: str = "document_storage"):
        """Initialize with local storage directory."""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        # Initialize embedding model (lightweight but effective)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # In-memory storage for chunks
        self.chunks: List[DocumentChunk] = []
        self.chunk_index: Dict[str, DocumentChunk] = {}
        
        # Load existing chunks on initialization
        self._load_chunks()
        
        logger.info(f"DocumentProcessor initialized with {len(self.chunks)} existing chunks")
    
    def _load_chunks(self) -> None:
        """Load chunks from disk storage."""
        try:
            chunks_file = self.storage_dir / "chunks.json"
            if chunks_file.exists():
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    chunks_data = json.load(f)
                
                self.chunks = []
                self.chunk_index = {}
                
                for chunk_data in chunks_data:
                    chunk = DocumentChunk.from_dict(chunk_data)
                    self.chunks.append(chunk)
                    self.chunk_index[chunk.chunk_id] = chunk
                
                logger.info(f"Loaded {len(self.chunks)} chunks from storage")
        except Exception as e:
            logger.error(f"Failed to load chunks: {e}")
            self.chunks = []
            self.chunk_index = {}
    
    def _save_chunks(self) -> None:
        """Save chunks to disk storage."""
        try:
            chunks_file = self.storage_dir / "chunks.json"
            with open(chunks_file, 'w', encoding='utf-8') as f:
                chunks_data = [chunk.to_dict() for chunk in self.chunks]
                json.dump(chunks_data, f, indent=2)
            logger.info(f"Saved {len(self.chunks)} chunks to storage")
        except Exception as e:
            logger.error(f"Failed to save chunks: {e}")
    
    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            chunk_size: Maximum characters per chunk
            overlap: Characters to overlap between chunks
        """
        # Clean and normalize text
        text = re.sub(r'\s+', ' ', text.strip())
        
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # If we're not at the end, try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings near the chunk boundary
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + chunk_size // 2:
                    end = sentence_end + 1
                else:
                    # Fall back to word boundary
                    word_end = text.rfind(' ', start, end)
                    if word_end > start:
                        end = word_end
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - overlap
            if start >= len(text):
                break
        
        return chunks
    
    async def add_document(
        self, 
        content: str, 
        filename: str, 
        metadata: Optional[Dict] = None
    ) -> int:
        """
        Add a document to the knowledge base.
        
        Returns the number of chunks created.
        """
        try:
            # Generate chunks
            text_chunks = self._chunk_text(content)
            logger.info(f"Created {len(text_chunks)} chunks for {filename}")
            
            # Remove existing chunks for this filename
            self.chunks = [c for c in self.chunks if c.filename != filename]
            self.chunk_index = {k: v for k, v in self.chunk_index.items() 
                              if v.filename != filename}
            
            # Process each chunk
            for i, text_chunk in enumerate(text_chunks):
                # Create unique chunk ID
                chunk_id = hashlib.md5(
                    f"{filename}_{i}_{text_chunk[:100]}".encode()
                ).hexdigest()
                
                # Generate embedding
                embedding = await asyncio.to_thread(
                    self.embedding_model.encode, 
                    text_chunk
                )
                
                # Create chunk object
                chunk = DocumentChunk(
                    text=text_chunk,
                    filename=filename,
                    chunk_id=chunk_id,
                    embedding=embedding,
                    metadata=metadata or {}
                )
                
                self.chunks.append(chunk)
                self.chunk_index[chunk_id] = chunk
            
            # Save to disk
            await asyncio.to_thread(self._save_chunks)
            
            logger.info(f"Added {len(text_chunks)} chunks from {filename}")
            return len(text_chunks)
            
        except Exception as e:
            logger.error(f"Failed to add document {filename}: {e}")
            raise
    
    async def search(
        self, 
        query: str, 
        top_k: int = 3, 
        similarity_threshold: float = 0.3
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Search for relevant chunks using cosine similarity.
        
        Returns list of (chunk, similarity_score) tuples.
        """
        try:
            if not self.chunks:
                logger.info("No chunks available for search")
                return []
            
            # Generate query embedding
            query_embedding = await asyncio.to_thread(
                self.embedding_model.encode, 
                query
            )
            
            # Calculate similarities
            similarities = []
            for chunk in self.chunks:
                if chunk.embedding is not None:
                    # Cosine similarity
                    similarity = np.dot(query_embedding, chunk.embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embedding)
                    )
                    similarities.append((chunk, float(similarity)))
            
            # Filter by threshold and sort by similarity
            relevant_chunks = [
                (chunk, sim) for chunk, sim in similarities 
                if sim >= similarity_threshold
            ]
            relevant_chunks.sort(key=lambda x: x[1], reverse=True)
            
            # Return top k results
            results = relevant_chunks[:top_k]
            
            logger.info(
                f"Search query: '{query}' - Found {len(results)} relevant chunks "
                f"(threshold: {similarity_threshold})"
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def get_document_stats(self) -> Dict[str, int]:
        """Get statistics about stored documents."""
        stats = {}
        for chunk in self.chunks:
            filename = chunk.filename
            stats[filename] = stats.get(filename, 0) + 1
        return stats
    
    def clear_document(self, filename: str) -> int:
        """Remove all chunks for a specific document."""
        initial_count = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.filename != filename]
        self.chunk_index = {k: v for k, v in self.chunk_index.items() 
                          if v.filename != filename}
        
        removed_count = initial_count - len(self.chunks)
        
        # Save updated chunks
        try:
            self._save_chunks()
            logger.info(f"Removed {removed_count} chunks for {filename}")
        except Exception as e:
            logger.error(f"Failed to save after clearing {filename}: {e}")
        
        return removed_count
    
    def clear_all(self) -> int:
        """Clear all documents and chunks."""
        count = len(self.chunks)
        self.chunks = []
        self.chunk_index = {}
        
        try:
            self._save_chunks()
            logger.info(f"Cleared all {count} chunks")
        except Exception as e:
            logger.error(f"Failed to save after clearing all: {e}")
        
        return count