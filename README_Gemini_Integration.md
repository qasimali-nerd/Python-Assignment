# Document QA Chatbot with Gemini Integration

## Overview

This project implements a Retrieval-Augmented Generation (RAG) Document QA Chatbot using Google's Gemini 2.5 Pro model. The system allows users to upload documents and ask questions about their content.

## Architecture

### Backend Components

1. **Gemini Integration** (`backend/gemini_llm.py`)
   - Custom wrapper for Google's Gemini 2.5 Pro model
   - Implements streaming responses and proper authentication
   - Uses Google Cloud Vertex AI for model access

2. **Document Processing** (`backend/document_processor.py`)
   - **NEW**: Custom RAG implementation with document chunking
   - Uses sentence-transformers for embeddings (all-MiniLM-L6-v2)
   - Implements cosine similarity search for relevant content retrieval
   - Lightweight alternative to vector databases like Milvus
   - Persistent storage using JSON files

3. **Agent Logic** (`backend/agent.py`)
   - **UPDATED**: Simplified agent without Agno dependencies
   - Integrates document search with Gemini responses
   - Provides context-aware answers based on uploaded documents

4. **FastAPI Server** (`backend/server.py`)
   - RESTful API endpoints for chat and file upload
   - Streaming responses for real-time chat experience
   - Runs on port 8082

### Frontend

5. **NiceGUI Interface** (`ui/main.py`)
   - Clean, responsive chat interface
   - File upload functionality for documents
   - Real-time streaming chat display
   - Runs on port 8088

## Key Features

### Document Processing & RAG

- **Smart Chunking**: Documents are split into overlapping chunks with sentence-boundary awareness
- **Vector Embeddings**: Uses sentence-transformers for semantic similarity
- **Similarity Search**: Cosine similarity with configurable threshold (default: 0.3)
- **Context Integration**: Relevant chunks are automatically included in prompts
- **Persistent Storage**: Documents and embeddings are stored locally for future sessions

### Chat Experience

- **Streaming Responses**: Real-time word-by-word response generation
- **Context Awareness**: Responses cite relevant document sections
- **Session Management**: Basic session tracking for conversation history
- **Error Handling**: Graceful fallbacks for various error scenarios

## Installation & Setup

### Prerequisites

- Python 3.8+
- Google Cloud Service Account JSON file with Vertex AI access
- Project ID: `aiml-365220` (or update in configuration)

### Quick Setup

1. **Install Dependencies**:
   ```bash
   python install_deps.py
   ```

2. **Configure Authentication**:
   - Place your Google Cloud service account JSON file in the project root
   - Name it `google-service-account.json` or update the path in the code

3. **Start the Backend**:
   ```bash
   cd backend
   python server.py
   ```

4. **Start the UI**:
   ```bash
   cd ui
   python main.py
   ```

5. **Access the Application**:
   - Open your browser to `http://localhost:8088`

## Usage

### Uploading Documents

1. Click the "Choose Files" button in the chat interface
2. Select PDF, TXT, or other text documents
3. Wait for the upload confirmation
4. The document will be processed and added to the knowledge base

### Asking Questions

1. Type your question in the chat input
2. The system will:
   - Search for relevant document content
   - Include context in the prompt to Gemini
   - Stream the response back in real-time
   - Cite document sources when relevant

### Example Interaction

```
User: What is the company's leave policy?

System: Based on the following information from the documents:

From Employee_Handbook.pdf (similarity: 0.85):
The company offers 15 days of paid vacation per year, plus 10 sick days and 2 personal days. Vacation days accrue monthly and can be carried over up to 5 days to the next year.

According to the Employee Handbook, the leave policy includes:
- 15 days of paid vacation annually
- 10 sick days per year
- 2 personal days
- Monthly accrual of vacation time
- Up to 5 days can be carried over to the next year
```

## Technical Details

### Document Chunking Strategy

- **Chunk Size**: 500 characters with 50 character overlap
- **Boundary Respect**: Prefers sentence endings, falls back to word boundaries
- **Metadata**: Tracks filename, chunk ID, and session information

### Embedding Model

- **Model**: `all-MiniLM-L6-v2` from sentence-transformers
- **Advantages**: 
  - Fast inference
  - Good semantic understanding
  - Lightweight (~80MB)
  - Multilingual support

### Search Algorithm

- **Method**: Cosine similarity between query and chunk embeddings
- **Threshold**: 0.3 (configurable)
- **Results**: Top 3 most relevant chunks
- **Fallback**: Generic response when no relevant content found

### Storage Format

Documents and embeddings are stored in `document_storage/chunks.json`:
```json
[
  {
    "text": "chunk content...",
    "filename": "document.pdf",
    "chunk_id": "md5_hash",
    "embedding": [0.1, 0.2, ...],
    "metadata": {"session_id": "default", "content_length": 1000}
  }
]
```

## Improvements Over Previous Version

1. **Simplified Architecture**: Removed complex Agno dependencies
2. **Better Document Processing**: Custom chunking with semantic awareness
3. **Reliable RAG**: Consistent document retrieval and integration
4. **Performance**: Lightweight embeddings with fast similarity search
5. **Debugging**: Clear logging and error handling
6. **Persistence**: Documents survive application restarts

## Configuration

### Environment Variables

- `GOOGLE_APPLICATION_CREDENTIALS`: Path to service account JSON
- `PROJECT_ID`: Google Cloud project ID (default: aiml-365220)

### Customizable Parameters

- Chunk size and overlap in `DocumentProcessor`
- Similarity threshold for search
- Number of results returned (top_k)
- Embedding model (change in `DocumentProcessor.__init__`)

## Troubleshooting

### Common Issues

1. **Import Errors**: Run `python install_deps.py` to install dependencies
2. **Authentication**: Ensure service account JSON is properly placed
3. **Port Conflicts**: Backend (8082) and UI (8088) ports must be available
4. **Document Upload**: Check file permissions and supported formats

### Debug Information

The system provides comprehensive logging:
- Document processing statistics
- Search result details with similarity scores
- Response generation steps
- Error context and fallbacks

## Future Enhancements

- Support for more document formats (DOCX, HTML, etc.)
- Better session management with conversation history
- Vector database integration for larger deployments
- Multi-tenant support with user-specific knowledge bases
- Advanced chunking strategies (semantic chunking, etc.)