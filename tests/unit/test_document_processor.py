"""
Unit tests for the document processor module.
Tests document chunking, embedding, and search functionality.
"""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import tempfile
import os
import json
import numpy as np

from backend.document_processor import DocumentProcessor, DocumentChunk


class TestDocumentChunk:
    """Test cases for DocumentChunk dataclass."""
    
    def test_chunk_creation(self):
        """Test creating a document chunk."""
        embedding = np.array([0.1, 0.2, 0.3])
        chunk = DocumentChunk(
            text="Test chunk content",
            filename="test.pdf",
            chunk_id="test-id",
            embedding=embedding,
            metadata={"test": "value"}
        )
        
        assert chunk.text == "Test chunk content"
        assert chunk.filename == "test.pdf"
        assert chunk.chunk_id == "test-id"
        assert np.array_equal(chunk.embedding, embedding)
        assert chunk.metadata == {"test": "value"}
    
    def test_chunk_to_dict(self):
        """Test converting chunk to dictionary."""
        embedding = np.array([0.1, 0.2, 0.3])
        chunk = DocumentChunk(
            text="Test content",
            filename="test.pdf", 
            chunk_id="test-id",
            embedding=embedding
        )
        
        data = chunk.to_dict()
        
        assert data["text"] == "Test content"
        assert data["filename"] == "test.pdf"
        assert data["chunk_id"] == "test-id"
        assert data["embedding"] == [0.1, 0.2, 0.3]
    
    def test_chunk_from_dict(self):
        """Test creating chunk from dictionary."""
        data = {
            "text": "Test content",
            "filename": "test.pdf",
            "chunk_id": "test-id",
            "embedding": [0.1, 0.2, 0.3],
            "metadata": {"test": "value"}
        }
        
        chunk = DocumentChunk.from_dict(data)
        
        assert chunk.text == "Test content"
        assert chunk.filename == "test.pdf"
        assert chunk.chunk_id == "test-id"
        assert np.array_equal(chunk.embedding, np.array([0.1, 0.2, 0.3]))
        assert chunk.metadata == {"test": "value"}


class TestDocumentProcessor:
    """Test cases for DocumentProcessor class."""
    
    def setup_method(self):
        """Setup test environment."""
        # Use temporary directory for tests
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Cleanup test environment."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    @patch('backend.document_processor.SentenceTransformer')
    def test_processor_initialization(self, mock_transformer):
        """Test processor initialization."""
        mock_model = MagicMock()
        mock_transformer.return_value = mock_model
        
        processor = DocumentProcessor(storage_dir=self.temp_dir)
        
        mock_transformer.assert_called_once_with('all-MiniLM-L6-v2')
        assert processor.storage_dir.name == os.path.basename(self.temp_dir)
        assert processor.embedding_model == mock_model
        assert processor.chunks == []
        assert processor.chunk_index == {}
    
    def test_chunk_text_simple(self):
        """Test text chunking with simple text."""
        with patch('backend.document_processor.SentenceTransformer'):
            processor = DocumentProcessor(storage_dir=self.temp_dir)
            
            text = "This is a short text that should not be chunked."
            chunks = processor._chunk_text(text, chunk_size=100)
            
            assert len(chunks) == 1
            assert chunks[0] == text
    
    def test_chunk_text_long(self):
        """Test text chunking with long text."""
        with patch('backend.document_processor.SentenceTransformer'):
            processor = DocumentProcessor(storage_dir=self.temp_dir)
            
            # Create text that will need chunking
            text = "This is sentence one. " * 20  # Long text
            chunks = processor._chunk_text(text, chunk_size=100, overlap=20)
            
            assert len(chunks) > 1
            # Check that chunks overlap
            assert any(chunk1 in chunk2 or chunk2 in chunk1 
                      for chunk1 in chunks 
                      for chunk2 in chunks 
                      if chunk1 != chunk2)
    
    def test_chunk_text_sentence_boundary(self):
        """Test that chunking respects sentence boundaries."""
        with patch('backend.document_processor.SentenceTransformer'):
            processor = DocumentProcessor(storage_dir=self.temp_dir)
            
            text = "First sentence here. Second sentence follows. Third sentence ends."
            chunks = processor._chunk_text(text, chunk_size=30)
            
            # Should break at sentence boundaries when possible
            for chunk in chunks:
                if not chunk.endswith('.'):
                    # If not ending with period, should be the last chunk
                    assert chunk == chunks[-1]
    
    @pytest.mark.asyncio
    @patch('backend.document_processor.SentenceTransformer')
    async def test_add_document(self, mock_transformer):
        """Test adding a document."""
        # Setup mock transformer
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=np.array([0.1, 0.2, 0.3]))
        mock_transformer.return_value = mock_model
        
        processor = DocumentProcessor(storage_dir=self.temp_dir)
        
        content = "This is test content. It has multiple sentences. Each will be processed."
        filename = "test.pdf"
        metadata = {"test": "value"}
        
        chunk_count = await processor.add_document(content, filename, metadata)
        
        assert chunk_count > 0
        assert len(processor.chunks) == chunk_count
        
        # Verify chunks have correct properties
        for chunk in processor.chunks:
            assert chunk.filename == filename
            assert chunk.metadata == metadata
            assert chunk.embedding is not None
            assert chunk.chunk_id is not None
    
    @pytest.mark.asyncio
    @patch('backend.document_processor.SentenceTransformer')
    async def test_search_with_results(self, mock_transformer):
        """Test search functionality with relevant results."""
        # Setup mock transformer
        mock_model = MagicMock()
        # Different embeddings for different content
        query_embedding = np.array([0.9, 0.1, 0.0])
        similar_embedding = np.array([0.8, 0.2, 0.0])  # Similar to query
        different_embedding = np.array([0.1, 0.1, 0.8])  # Different from query
        
        mock_model.encode.side_effect = [
            similar_embedding,  # For first chunk
            different_embedding,  # For second chunk  
            query_embedding  # For search query
        ]
        mock_transformer.return_value = mock_model
        
        processor = DocumentProcessor(storage_dir=self.temp_dir)
        
        # Add documents
        await processor.add_document("Similar content here", "doc1.pdf")
        await processor.add_document("Very different content", "doc2.pdf")
        
        # Search for content
        results = await processor.search("Similar query text", top_k=2, similarity_threshold=0.5)
        
        # Should find the similar chunk but not the different one
        assert len(results) >= 1
        chunk, similarity = results[0]
        assert similarity > 0.5
        assert chunk.filename == "doc1.pdf"
    
    @pytest.mark.asyncio
    @patch('backend.document_processor.SentenceTransformer') 
    async def test_search_no_results(self, mock_transformer):
        """Test search with no relevant results."""
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([0.1, 0.2, 0.3])
        mock_transformer.return_value = mock_model
        
        processor = DocumentProcessor(storage_dir=self.temp_dir)
        
        # Add document with low similarity
        await processor.add_document("Completely unrelated content", "doc.pdf")
        
        # Set up different embeddings to ensure low similarity
        mock_model.encode.side_effect = [
            np.array([1.0, 0.0, 0.0]),  # Document embedding
            np.array([0.0, 1.0, 0.0])   # Query embedding (orthogonal)
        ]
        
        results = await processor.search("Different query", similarity_threshold=0.8)
        
        # Should find no results above threshold
        assert len(results) == 0
    
    @patch('backend.document_processor.SentenceTransformer')
    def test_get_document_stats(self, mock_transformer):
        """Test document statistics."""
        mock_transformer.return_value = MagicMock()
        
        processor = DocumentProcessor(storage_dir=self.temp_dir)
        
        # Add mock chunks
        chunk1 = DocumentChunk("content1", "doc1.pdf", "id1")
        chunk2 = DocumentChunk("content2", "doc1.pdf", "id2") 
        chunk3 = DocumentChunk("content3", "doc2.pdf", "id3")
        
        processor.chunks = [chunk1, chunk2, chunk3]
        
        stats = processor.get_document_stats()
        
        assert stats == {"doc1.pdf": 2, "doc2.pdf": 1}
    
    @patch('backend.document_processor.SentenceTransformer')
    def test_clear_document(self, mock_transformer):
        """Test clearing specific document."""
        mock_transformer.return_value = MagicMock()
        
        processor = DocumentProcessor(storage_dir=self.temp_dir)
        
        # Add mock chunks
        chunk1 = DocumentChunk("content1", "doc1.pdf", "id1")
        chunk2 = DocumentChunk("content2", "doc1.pdf", "id2")
        chunk3 = DocumentChunk("content3", "doc2.pdf", "id3")
        
        processor.chunks = [chunk1, chunk2, chunk3]
        processor.chunk_index = {"id1": chunk1, "id2": chunk2, "id3": chunk3}
        
        # Clear doc1.pdf
        removed_count = processor.clear_document("doc1.pdf")
        
        assert removed_count == 2
        assert len(processor.chunks) == 1
        assert processor.chunks[0].filename == "doc2.pdf"
        assert len(processor.chunk_index) == 1
    
    @patch('backend.document_processor.SentenceTransformer')
    def test_clear_all(self, mock_transformer):
        """Test clearing all documents."""
        mock_transformer.return_value = MagicMock()
        
        processor = DocumentProcessor(storage_dir=self.temp_dir)
        
        # Add mock chunks
        processor.chunks = [
            DocumentChunk("content1", "doc1.pdf", "id1"),
            DocumentChunk("content2", "doc2.pdf", "id2")
        ]
        
        removed_count = processor.clear_all()
        
        assert removed_count == 2
        assert len(processor.chunks) == 0
        assert len(processor.chunk_index) == 0
    
    @patch('backend.document_processor.SentenceTransformer')
    def test_save_and_load_chunks(self, mock_transformer):
        """Test saving and loading chunks from disk."""
        mock_transformer.return_value = MagicMock()
        
        # Create processor and add chunks
        processor1 = DocumentProcessor(storage_dir=self.temp_dir)
        
        chunk = DocumentChunk(
            text="Test content",
            filename="test.pdf",
            chunk_id="test-id",
            embedding=np.array([0.1, 0.2, 0.3]),
            metadata={"test": "value"}
        )
        
        processor1.chunks = [chunk]
        processor1.chunk_index = {"test-id": chunk}
        processor1._save_chunks()
        
        # Create new processor and verify it loads the chunks
        processor2 = DocumentProcessor(storage_dir=self.temp_dir)
        
        assert len(processor2.chunks) == 1
        assert processor2.chunks[0].text == "Test content"
        assert processor2.chunks[0].filename == "test.pdf"
        assert np.array_equal(processor2.chunks[0].embedding, np.array([0.1, 0.2, 0.3]))