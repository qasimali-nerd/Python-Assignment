"""
PDF text extraction with validation and error handling.
Lightweight implementation focusing on clean text extraction.
"""

import logging
import tempfile
from pathlib import Path
from typing import Optional

import aiofiles
from pypdf import PdfReader
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Configuration constants
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
MIN_TEXT_LENGTH = 10  # Minimum meaningful text
SUPPORTED_EXTENSIONS = {".pdf"}


class DocumentMetadata(BaseModel):
    """Metadata extracted from PDF document."""
    filename: str
    page_count: int
    text_length: int
    file_size: int
    has_content: bool


class DocumentParseError(Exception):
    """Custom exception for document parsing errors."""


class PDFLoader:
    """
    Clean, minimal PDF text extraction.
    
    Design decision: Support only PDF to keep dependencies light and parsing
    simple. Uses pypdf for extraction as it's lightweight and doesn't require
    external system dependencies like poppler.
    """
    
    @staticmethod
    async def validate_file(file_path: Path, original_filename: str) -> None:
        """
        Validate uploaded file meets requirements.
        
        Args:
            file_path: Path to the uploaded file
            original_filename: Original filename from upload
            
        Raises:
            DocumentParseError: If file doesn't meet validation criteria
        """
        # Check file extension
        file_ext = Path(original_filename).suffix.lower()
        if file_ext not in SUPPORTED_EXTENSIONS:
            supported_formats = ", ".join(SUPPORTED_EXTENSIONS)
            msg = (
                f"Unsupported file type: {file_ext}. "
                f"Supported formats: {supported_formats}"
            )
            raise DocumentParseError(msg)
        
        # Check file size
        file_size = file_path.stat().st_size
        if file_size == 0:
            msg = "File is empty"
            raise DocumentParseError(msg)
        
        if file_size > MAX_FILE_SIZE:
            file_mb = file_size / (1024 * 1024)
            max_mb = MAX_FILE_SIZE / (1024 * 1024)
            msg = f"File too large: {file_mb:.1f}MB. Maximum size: {max_mb}MB"
            raise DocumentParseError(msg)
        
        logger.info(
            "File validation passed: %s (%d bytes)",
            original_filename,
            file_size
        )
    
    @staticmethod
    async def extract_text(file_path: Path) -> tuple[str, DocumentMetadata]:
        """
        Extract text content from PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Tuple of (extracted_text, metadata)
            
        Raises:
            DocumentParseError: If extraction fails or content is insufficient
        """
        try:
            # Read PDF using pypdf - handles most PDF formats cleanly
            reader = PdfReader(str(file_path))
            
            if len(reader.pages) == 0:
                msg = "PDF contains no pages"
                raise DocumentParseError(msg)
            
            # Extract text from all pages
            text_parts = []
            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text.strip():  # Only add non-empty pages
                        # Clean up whitespace but preserve structure
                        cleaned_text = " ".join(page_text.split())
                        text_parts.append(f"[Page {page_num + 1}]\n{cleaned_text}")
                except (AttributeError, ValueError, TypeError) as e:
                    logger.warning(
                        "Failed to extract text from page %d: %s",
                        page_num + 1,
                        e
                    )
                    continue
            
            if not text_parts:
                msg = "No text content found in PDF"
                raise DocumentParseError(msg)
            
            # Combine all page text
            full_text = "\n\n".join(text_parts)
            
            # Validate extracted content
            if len(full_text.strip()) < MIN_TEXT_LENGTH:
                msg = f"Insufficient text content: {len(full_text)} characters (minimum: {MIN_TEXT_LENGTH})"
                raise DocumentParseError(msg)
            
            # Create metadata
            metadata = DocumentMetadata(
                filename=file_path.name,
                page_count=len(reader.pages),
                text_length=len(full_text),
                file_size=file_path.stat().st_size,
                has_content=True
            )
            
            logger.info(
                "Successfully extracted text: %d pages, %d characters",
                metadata.page_count,
                metadata.text_length
            )
            
            return full_text, metadata
            
        except DocumentParseError:
            # Re-raise our custom errors
            raise
        except Exception as e:
            # Wrap unexpected errors
            logger.exception("PDF extraction failed")
            msg = f"Failed to parse PDF: {e!s}"
            raise DocumentParseError(msg) from e
    
    @staticmethod
    async def process_upload(
        file_content: bytes, 
        filename: str
    ) -> tuple[str, DocumentMetadata]:
        """
        Process uploaded file from bytes to extracted text.
        
        Args:
            file_content: Raw file bytes
            filename: Original filename
            
        Returns:
            Tuple of (extracted_text, metadata)
            
        Raises:
            DocumentParseError: If processing fails at any stage
        """
        # Write to temporary file for processing
        # Using temp file for security and to avoid memory issues with large files
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            
            try:
                # Write uploaded content to temp file
                async with aiofiles.open(temp_path, "wb") as f:
                    await f.write(file_content)
                
                # Validate file
                await PDFLoader.validate_file(temp_path, filename)
                
                # Extract text and metadata
                text, metadata = await PDFLoader.extract_text(temp_path)
                
                # Update metadata with original filename
                metadata.filename = filename
                
                return text, metadata
                
            finally:
                # Clean up temp file
                try:
                    temp_path.unlink()
                except (FileNotFoundError, PermissionError) as e:
                    logger.warning("Failed to clean up temp file: %s", e)


async def load_pdf(file_content: bytes, filename: str) -> tuple[str, DocumentMetadata]:
    """
    Convenience function for PDF loading.
    
    Args:
        file_content: Raw PDF file bytes
        filename: Original filename
        
    Returns:
        Tuple of (extracted_text, metadata)
    """
    return await PDFLoader.process_upload(file_content, filename)