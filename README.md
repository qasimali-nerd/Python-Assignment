# RAG Document QA Chatbot

A minimal, production-ready RAG chatbot built with FastAPI, Agno, and NiceGUI. Features streaming responses, PDF document upload/parsing, and async status signals. **Now powered by Google Gemini** for advanced natural language generation.

## 🚀 New: Gemini Integration

This project has been upgraded to use **Google's Gemini** instead of OpenAI! See [GEMINI_INTEGRATION.md](./GEMINI_INTEGRATION.md) for detailed migration guide and configuration options.

### Key Benefits of Gemini Integration:
- **Advanced Reasoning**: Gemini 2.5 Pro provides superior reasoning capabilities
- **Multimodal Support**: Ready for image/audio input (future enhancement)
- **Grounded Generation**: Built-in Google Search integration
- **Cost Effective**: Competitive pricing with Google Cloud
- **Enhanced Safety**: Configurable content filtering

## Architecture

This application follows a clean separation of concerns:

- **Backend** (`backend/`): FastAPI server with streaming endpoints and agent orchestration
- **Agent** (`backend/agent.py`): Agno-based agent with **Gemini integration** and session management
- **LLM Integration** (`backend/gemini_llm.py`): Custom Gemini wrapper for Agno compatibility
- **PDF Processing** (`backend/pdf_loader.py`): Lightweight PDF text extraction with validation
- **UI** (`ui/main.py`): NiceGUI interface consuming the FastAPI backend
- **Tests** (`tests/`): Comprehensive unit and integration testing

### Key Design Decisions

- **Streaming First**: All chat responses stream token-by-token via FastAPI's streaming response
- **Gemini Native**: Built specifically for Google's Gemini models with advanced features
- **Agno Session Management**: Leverages Agno's built-in session/history features for conversation memory
- **Async Everywhere**: Non-blocking I/O throughout the request pipeline
- **Pydantic Models**: Type-safe data structures with validation
- **Minimal Abstractions**: Only necessary layers, well-documented reasoning

follow the white rabbit number (^299792458)

## Setup

### Prerequisites
- Python 3.13+
- Google Cloud service account with Vertex AI enabled
- Gemini API access

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd rag-chatbot
```

2. Create virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -e ".[dev]"
```

4. Configure environment:
```bash
cp .env.example .env
# Place your Google Cloud service account JSON file as google-service-account.json
# Edit .env with your Google Cloud project settings if needed
```

5. **Setup Google Cloud Authentication**:
   - Place your Google Cloud service account JSON file as `google-service-account.json` in the project root
   - Ensure the service account has Vertex AI permissions
   - See [GEMINI_INTEGRATION.md](./GEMINI_INTEGRATION.md) for detailed setup instructions

### Running the Application

1. Start the FastAPI backend:
```bash
cd backend
python -m uvicorn server:app --reload --host localhost --port 8000
```

2. Start the NiceGUI frontend:
```bash
cd ui
python main.py
```

3. Open your browser to `http://localhost:8080`

## Testing

Run all tests:
```bash
pytest
```

Run specific test categories:
```bash
# Unit tests only
pytest tests/unit/

# Integration tests only
pytest tests/integration/

# With coverage
pytest --cov=backend --cov=ui
```

## Cursor/IDE Configuration

This project is optimized for Cursor with the following setup:

### MCP Servers
- **FastAPI docs**: Integrated FastAPI documentation indexing
- **Agno docs**: Agent framework documentation and examples
- **NiceGUI docs**: UI framework documentation
- **Google Cloud docs**: Vertex AI and Gemini API reference

### Linting & Formatting
- **Ruff**: Fast Python linter with comprehensive rule set
- **Black**: Code formatter with 88-character line length
- **MyPy**: Static type checking with strict mode enabled

Configuration is in `pyproject.toml` with these key settings:
- Python 3.13+ target version
- Strict type checking enabled
- Async-friendly testing setup
- Modern typing syntax enforced

### .cursorrules Setup
```
# Focus on minimal, clean abstractions
- Prefer Agno built-ins over custom implementations
- Use async/await everywhere for I/O
- Type everything with modern Python syntax
- Keep functions small and single-purpose
- Document design decisions in comments

# Testing requirements
- Write tests that fail loudly
- No mocks in integration tests
- Use real sample data in tests/data/
```

### IDE Features Enabled
- **Auto-formatting**: Black on save
- **Linting**: Real-time Ruff feedback
- **Type checking**: MyPy integration with error highlighting
- **Test runner**: Pytest integration with async support
- **Documentation**: Inline docs for all libraries

### What Actually Helped
- **MCP integration**: Instant access to framework documentation while coding
- **Type checking**: Caught integration issues before runtime
- **Test runner**: Fast feedback on streaming endpoint behavior
- **Auto-formatting**: Consistent code style without thinking

## API Documentation

### Streaming Chat Endpoint
```
POST /api/chat/stream
Content-Type: application/json

{
  "message": "What's in the uploaded document?",
  "session_id": "optional-session-id"
}

Response: Server-Sent Events stream
```

### PDF Upload Endpoint
```
POST /api/documents/upload
Content-Type: multipart/form-data

file: <pdf-file>
session_id: <optional-session-id>

Response: 201 Created with document metadata
```

### Health Check
```
GET /health
Response: {"status": "healthy", "timestamp": "..."}
```

## Trade-offs & Limitations

### Current Trade-offs
1. **PDF-only support**: Keeps parser simple and dependency-light
2. **In-memory storage**: No persistence beyond session lifetime
3. **Single-user sessions**: No multi-tenant isolation
4. **Basic error handling**: Minimal retry/fallback logic

### What We'd Add Next
1. **Document persistence**: PostgreSQL with vector embeddings
2. **Multi-format support**: DOCX, TXT, Markdown parsing
3. **Advanced RAG**: Chunking strategies, reranking, citations
4. **User management**: Authentication, session persistence
5. **Monitoring**: Metrics, tracing, alerting
6. **Deployment**: Docker, Kubernetes, CI/CD pipeline

### Known Limitations
- File upload size limited to 10MB
- No document chunking for very long PDFs
- Session data lost on server restart
- Single OpenAI model supported

## Project Structure

```
rag-chatbot/
├── backend/
│   ├── agent.py           # Agno agent setup and configuration
│   ├── pdf_loader.py      # PDF parsing with validation
│   └── server.py          # FastAPI app with streaming endpoints
├── ui/
│   └── main.py           # NiceGUI interface
├── tests/
│   ├── unit/
│   │   ├── test_agent.py
│   │   └── test_pdf_loader.py
│   ├── integration/
│   │   ├── test_streaming.py
│   │   └── test_upload_and_query.py
│   └── data/
│       ├── sample.pdf
│       ├── empty.pdf
│       └── corrupted.pdf
├── pyproject.toml        # Dependencies and tool configuration
├── .env.example         # Environment template
├── .gitignore
└── README.md
```

---

Built with ❤️ using FastAPI, Agno, NiceGUI, and Google Gemini.