# Test Suite Documentation

## Overview

The test suite has been completely updated to work with the new document processor implementation. We've moved away from PDF-specific processing to a general document processing approach with vector embeddings.

## Test Structure

### Unit Tests (`tests/unit/`)

1. **`test_agent.py`** - Updated for new DocumentQAAgent
   - Tests Gemini integration instead of Agno
   - Tests document processor integration
   - Tests streaming chat functionality
   - Tests document statistics and management
   - **Key Changes**: Removed Agno dependencies, added DocumentProcessor mocking

2. **`test_document_processor.py`** - New comprehensive test suite
   - Tests DocumentChunk dataclass
   - Tests document chunking algorithms
   - Tests vector embedding and similarity search
   - Tests persistent storage functionality
   - **Coverage**: All core RAG functionality

3. **`test_gemini_llm.py`** - New test suite for Gemini integration
   - Tests model initialization and configuration
   - Tests credential handling
   - Tests response generation
   - Tests streaming functionality
   - **Coverage**: Complete LLM integration

4. **`test_pdf_loader.py`** - Legacy compatibility tests
   - Documents migration from PDF-specific to general processing
   - Tests basic document validation concepts
   - **Status**: Placeholder for backward compatibility

### Integration Tests (`tests/integration/`)

1. **`test_streaming.py`** - Updated for new backend
   - **Port Updated**: Now uses `localhost:8082` (new backend port)
   - Tests streaming chat endpoints
   - Tests session management
   - Tests error handling

2. **`test_upload_and_query.py`** - Updated for new document processing
   - **Port Updated**: Now uses `localhost:8082`
   - Tests complete upload → query workflow
   - Tests with text content (more reliable than fake PDFs)
   - Tests leave policy question answering
   - **Key Change**: Tests actual document retrieval with realistic content

### Test Configuration

**`conftest.py`** - Test fixtures and configuration
- Temporary directory fixture for isolated testing
- Sample document content with realistic employee handbook data
- Mock embeddings for similarity search testing
- Sample chat messages for conversation testing

## Running Tests

### Quick Unit Tests
```bash
python quick_test.py
```

### Complete Test Suite
```bash
python run_tests.py
```

### Manual Test Commands
```bash
# Unit tests only
python -m pytest tests/unit/ -v

# Integration tests (requires servers running)
python -m pytest tests/integration/ -v

# All tests with coverage
python -m pytest tests/ -v --cov=backend --cov-report=html
```

## Test Dependencies

All testing dependencies are included in `requirements.txt`:
- `pytest==7.4.3` - Test framework
- `pytest-asyncio==0.21.1` - Async test support
- `pytest-cov==4.1.0` - Coverage reporting
- `httpx==0.25.2` - HTTP client for integration tests

## Key Testing Improvements

### 1. Realistic Test Data
- Uses actual employee handbook content for testing
- Tests real leave policy questions
- Validates document retrieval accuracy

### 2. Better Mocking Strategy
- Mocks sentence-transformers for unit tests
- Mocks Gemini API calls
- Isolated testing of each component

### 3. Comprehensive Coverage
- Tests all major functionality paths
- Tests error handling and edge cases
- Tests both success and failure scenarios

### 4. Integration Test Reliability
- Tests actual document processing workflow
- Validates RAG functionality end-to-end
- Tests streaming chat with document context

## Migration Notes

### What Changed
- **From**: Agno-based agent with PDF-only processing
- **To**: Custom agent with general document processing and vector search

### Test Adaptations
1. **Agent Tests**: Removed Agno mocking, added DocumentProcessor mocking
2. **Document Processing**: New comprehensive test suite for chunking and search
3. **LLM Tests**: New Gemini-specific test suite
4. **Integration**: Updated ports and realistic test scenarios

### Backward Compatibility
- Legacy test files preserved with migration documentation
- Test names kept consistent where possible
- New functionality clearly documented

## Expected Test Results

### Unit Tests
- **Pass Rate**: Should be 100% with proper mocking
- **Coverage**: >90% for core backend functionality
- **Speed**: Fast execution (under 30 seconds)

### Integration Tests
- **Requirements**: Backend server must be running on port 8082
- **Pass Rate**: Dependent on server health and Gemini API access
- **Coverage**: End-to-end RAG functionality validation

## Troubleshooting

### Common Issues
1. **Import Errors**: Run `python install_deps.py`
2. **Integration Test Failures**: Ensure backend server is running
3. **Mocking Issues**: Check that all external dependencies are properly mocked

### Debug Information
- All tests include comprehensive logging
- Error messages indicate specific failure points
- Coverage reports highlight untested code paths

## Future Enhancements

### Additional Test Coverage
1. Load testing for document processing
2. Performance benchmarks for similarity search
3. Memory usage testing for large documents
4. Concurrent user testing

### Test Automation
1. GitHub Actions integration
2. Pre-commit hooks for test validation
3. Automated coverage reporting
4. Integration with deployment pipeline