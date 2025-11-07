# Gemini Integration Guide

## Overview

This document describes the integration of Google's Gemini (formerly Bard) large language model into the RAG Document QA Chatbot. The integration replaces the original OpenAI implementation with Google Cloud's Vertex AI and Gemini models.

## Architecture Changes

### Previous Architecture (OpenAI-based)
```
FastAPI Server → Agno Agent → OpenAI Chat → OpenAI API
```

### New Architecture (Gemini-based)
```
FastAPI Server → Agno Agent → GeminiChat → Google Cloud Vertex AI → Gemini Model
```

## Key Components

### 1. GeminiChat (`backend/gemini_llm.py`)

A custom LLM wrapper that adapts Google's Gemini API to work with the Agno framework.

**Key Features:**
- Inherits from `agno.models.base.Model`
- Implements required Agno Model interface methods
- Supports both streaming and non-streaming responses
- Handles Google Cloud authentication
- Provides safety settings configuration
- Supports grounded generation with Google Search

**Key Methods:**
- `response()`: Generate single response from messages
- `aresponse()`: Async version of response
- `astream_response()`: Stream response tokens
- `generate_with_grounding()`: Response with Google Search integration

### 2. DocumentQAAgent Updates (`backend/agent.py`)

Modified to use GeminiChat instead of OpenAIChat.

**Changes:**
- Updated constructor to accept `project_id` and `credentials_path`
- Replaced OpenAI-specific configuration with Gemini configuration
- Updated default model to `gemini-2.5-pro`

### 3. Server Configuration (`backend/server.py`)

Updated startup configuration for Google Cloud environment.

**Environment Variables:**
- `GEMINI_MODEL`: Model name (default: `gemini-2.5-pro`)
- `GOOGLE_CLOUD_PROJECT`: GCP project ID (default: `aiml-365220`)
- `GOOGLE_APPLICATION_CREDENTIALS`: Path to service account JSON

## Dependencies

### New Dependencies Added to `pyproject.toml`

```toml
# Google Cloud dependencies
"google-genai>=0.3.0",
"vertexai>=1.60.0",
"google-cloud-aiplatform>=1.60.0",
```

### Installation
```bash
pip install google-genai vertexai google-cloud-aiplatform
```

## Authentication Setup

### 1. Google Cloud Service Account

Place your Google Cloud service account JSON file as `google-service-account.json` in the project root.

**Required Service Account Permissions:**
- Vertex AI User
- AI Platform Developer
- (Optional) Search and Intelligence API User (for grounded generation)

### 2. Environment Configuration

Copy `.env.example` to `.env` and configure:

```bash
# Google Cloud / Gemini Configuration
GOOGLE_APPLICATION_CREDENTIALS=google-service-account.json
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
GEMINI_MODEL=gemini-2.5-pro

# Server Configuration
HOST=localhost
PORT=8000

# UI Configuration
UI_PORT=8080

# Development
DEBUG=false
```

## Available Gemini Models

The integration supports various Gemini models:

- `gemini-2.5-pro` (default) - Most capable model
- `gemini-2.5-flash` - Faster, lighter model
- `gemini-2.5-flash-preview-04-17` - Preview version

## Configuration Options

### Generation Configuration

The `GeminiChat` class uses the following default configuration:

```python
generation_config = types.GenerateContentConfig(
    temperature=0.7,        # Creativity/randomness (0.0-1.0)
    top_p=0.95,            # Nucleus sampling threshold
    max_output_tokens=8192, # Maximum response length
    response_modalities=["TEXT"],
    safety_settings=[...]   # Content safety filters
)
```

### Safety Settings

All safety categories are set to "OFF" to allow maximum flexibility:
- `HARM_CATEGORY_HATE_SPEECH`
- `HARM_CATEGORY_DANGEROUS_CONTENT`
- `HARM_CATEGORY_SEXUALLY_EXPLICIT`
- `HARM_CATEGORY_HARASSMENT`

**Note:** Adjust safety settings based on your use case and compliance requirements.

## Usage Examples

### Basic Chat
```python
from backend.agent import init_agent, get_agent

# Initialize with Gemini
agent = init_agent(
    model="gemini-2.5-pro",
    project_id="your-project-id",
    credentials_path="google-service-account.json"
)

# Chat
response = await agent.chat("Hello, how are you?", session_id="user123")
```

### Document Q&A
```python
# Add document
await agent.add_document(
    content="Your document content here...",
    filename="example.pdf",
    session_id="user123"
)

# Ask questions about the document
response = await agent.chat(
    "What are the main points in the document?",
    session_id="user123"
)
```

### Streaming Chat
```python
async for chunk in agent.stream_chat("Tell me a story", session_id="user123"):
    print(chunk.content, end="", flush=True)
```

## File Structure

```
backend/
├── agent.py           # Main agent with Gemini integration
├── gemini_llm.py      # GeminiChat implementation
├── llm.py             # Original LLM abstraction (reference)
├── llm_config.py      # Vertex AI configuration (reference)
├── server.py          # FastAPI server with Gemini setup
└── pdf_loader.py      # PDF processing (unchanged)
```

## Testing

### Unit Tests
```bash
# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=backend --cov-report=html
```

### Manual Testing
```bash
# Test agent initialization
python -c "from backend.agent import init_agent; agent = init_agent(); print('✅ Gemini integration working!')"

# Test server startup
python -m uvicorn backend.server:app --reload
```

## Troubleshooting

### Common Issues

1. **Authentication Errors**
   - Ensure `GOOGLE_APPLICATION_CREDENTIALS` points to valid service account JSON
   - Verify service account has required permissions
   - Check GCP project ID is correct

2. **Model Not Found**
   - Verify model name (e.g., `gemini-2.5-pro`)
   - Check if model is available in your region
   - Ensure Vertex AI API is enabled

3. **Import Errors**
   - Install all required dependencies: `pip install -r requirements.txt`
   - Ensure virtual environment is activated

4. **Rate Limiting**
   - Implement retry logic with exponential backoff
   - Check Vertex AI quotas and limits
   - Consider using different model variants

### Debug Mode

Enable detailed logging:
```python
import logging
logging.getLogger("backend.gemini_llm").setLevel(logging.DEBUG)
```

## Performance Considerations

### Response Times
- `gemini-2.5-pro`: ~2-5 seconds for complex queries
- `gemini-2.5-flash`: ~1-3 seconds, optimized for speed

### Cost Optimization
- Use `gemini-2.5-flash` for simpler queries
- Implement response caching for repeated questions
- Monitor token usage and optimize prompts

## Security Best Practices

1. **Credential Security**
   - Never commit service account JSON files
   - Use IAM with least privilege principle
   - Rotate service account keys regularly

2. **Content Filtering**
   - Review and adjust safety settings for your use case
   - Implement additional content validation if needed

3. **Network Security**
   - Use HTTPS in production
   - Configure CORS appropriately
   - Implement rate limiting

## Migration Notes

### From OpenAI to Gemini

1. **Model Capabilities**
   - Gemini supports multimodal input (text, images, audio)
   - Different tokenization and context limits
   - Different response formatting

2. **API Differences**
   - Gemini uses Google Cloud authentication
   - Different parameter names and structures
   - Safety settings work differently

3. **Backward Compatibility**
   - OpenAI dependencies kept for potential future use
   - Agent interface remains the same
   - All existing endpoints work unchanged

## Future Enhancements

1. **Multimodal Support**
   - Add image processing capabilities
   - Support for audio input/output

2. **Advanced Features**
   - Function calling integration
   - Tool use capabilities
   - Enhanced grounding with custom sources

3. **Performance Optimization**
   - Response caching
   - Batch processing
   - Load balancing across regions

## Support

For issues and questions:
1. Check this documentation
2. Review error logs
3. Consult Google Cloud Vertex AI documentation
4. Check Agno framework documentation

## Changelog

### v1.0.0 (Current)
- Initial Gemini integration
- GeminiChat implementation
- Agno framework compatibility
- Authentication setup
- Basic streaming support
- Grounded generation capability