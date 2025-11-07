"""
Unit tests for the PDF loader module.
Tests PDF parsing, validation, and error handling.
"""

import pytest
from pathlib import Path
from unittest.mock import patch, mock_open, MagicMock

from backend.pdf_loader import PDFLoader, DocumentParseError, load_pdf


class TestPDFLoader:
    """Test cases for PDFLoader class."""
    
    @pytest.mark.asyncio
    async def test_validate_file_success(self):
        """Test successful file validation."""
        # Create a mock file path
        mock_path = MagicMock()
        mock_path.stat.return_value.st_size = 1024  # 1KB file
        
        # Should not raise any exception
        await PDFLoader.validate_file(mock_path, "test.pdf")
    
    @pytest.mark.asyncio  
    async def test_validate_file_unsupported_extension(self):
        """Test validation fails for unsupported file types."""
        mock_path = MagicMock()
        mock_path.stat.return_value.st_size = 1024
        
        with pytest.raises(DocumentParseError, match="Unsupported file type"):
            await PDFLoader.validate_file(mock_path, "test.txt")
    
    @pytest.mark.asyncio
    async def test_validate_file_empty(self):
        """Test validation fails for empty files."""
        mock_path = MagicMock()
        mock_path.stat.return_value.st_size = 0
        
        with pytest.raises(DocumentParseError, match="File is empty"):
            await PDFLoader.validate_file(mock_path, "test.pdf")
    
    @pytest.mark.asyncio
    async def test_validate_file_too_large(self):
        """Test validation fails for files that are too large."""
        mock_path = MagicMock()
        mock_path.stat.return_value.st_size = 11 * 1024 * 1024  # 11MB
        
        with pytest.raises(DocumentParseError, match="File too large"):
            await PDFLoader.validate_file(mock_path, "test.pdf")
    
    @pytest.mark.asyncio
    async def test_extract_text_success(self):
        """Test successful text extraction from PDF."""
        with patch("backend.pdf_loader.PdfReader") as mock_reader:
            # Mock PDF reader setup
            mock_page = MagicMock()
            mock_page.extract_text.return_value = "Test content from page"
            
            mock_reader_instance = MagicMock()
            mock_reader_instance.pages = [mock_page]
            mock_reader.return_value = mock_reader_instance
            
            # Mock file path
            mock_path = Path("test.pdf")
            with patch.object(mock_path, "stat") as mock_stat:
                mock_stat.return_value.st_size = 1024
                
                text, metadata = await PDFLoader.extract_text(mock_path)
                
                # Verify text extraction
                assert "Test content from page" in text
                assert metadata.page_count == 1
                assert metadata.text_length > 0
                assert metadata.filename == "test.pdf"
    
    @pytest.mark.asyncio
    async def test_extract_text_no_pages(self):
        """Test extraction fails for PDFs with no pages."""
        with patch("backend.pdf_loader.PdfReader") as mock_reader:
            mock_reader_instance = MagicMock()
            mock_reader_instance.pages = []
            mock_reader.return_value = mock_reader_instance
            
            mock_path = Path("test.pdf")
            
            with pytest.raises(DocumentParseError, match="PDF contains no pages"):
                await PDFLoader.extract_text(mock_path)
    
    @pytest.mark.asyncio
    async def test_extract_text_no_content(self):
        """Test extraction fails when no text content is found."""
        with patch("backend.pdf_loader.PdfReader") as mock_reader:
            # Mock page with no text
            mock_page = MagicMock()
            mock_page.extract_text.return_value = ""
            
            mock_reader_instance = MagicMock()
            mock_reader_instance.pages = [mock_page]
            mock_reader.return_value = mock_reader_instance
            
            mock_path = Path("test.pdf")
            
            with pytest.raises(DocumentParseError, match="No text content found"):
                await PDFLoader.extract_text(mock_path)
    
    @pytest.mark.asyncio
    async def test_process_upload_success(self):
        """Test successful file upload processing."""
        with patch("backend.pdf_loader.PDFLoader.validate_file") as mock_validate, \
             patch("backend.pdf_loader.PDFLoader.extract_text") as mock_extract, \
             patch("backend.pdf_loader.aiofiles.open", mock_open()):
            
            # Setup mocks
            mock_metadata = MagicMock()
            mock_metadata.filename = "original.pdf"
            mock_extract.return_value = ("Extracted text", mock_metadata)
            
            result_text, result_metadata = await PDFLoader.process_upload(
                b"fake pdf content", 
                "original.pdf"
            )
            
            assert result_text == "Extracted text"
            assert result_metadata.filename == "original.pdf"
            mock_validate.assert_called_once()
            mock_extract.assert_called_once()


class TestLoadPdfFunction:
    """Test cases for the load_pdf convenience function."""
    
    @pytest.mark.asyncio
    async def test_load_pdf(self):
        """Test the load_pdf convenience function."""
        with patch("backend.pdf_loader.PDFLoader.process_upload") as mock_process:
            mock_process.return_value = ("text", "metadata")
            
            text, metadata = await load_pdf(b"content", "test.pdf")
            
            assert text == "text"
            assert metadata == "metadata"
            mock_process.assert_called_once_with(b"content", "test.pdf")