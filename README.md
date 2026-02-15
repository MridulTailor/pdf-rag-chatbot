# PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows you to upload PDF documents and ask questions about their content. The system uses vector embeddings and semantic search to retrieve relevant information and generates answers with citations.

## Features

- Upload and process multiple PDF documents
- Persistent vector storage (index saved to disk)
- Semantic search using HuggingFace embeddings
- Question answering with Llama 3 via Ollama
- Automatic citation of sources (page numbers and document names)
- Interactive chat interface with conversation history
- Export chat history as JSON
- Performance metrics and statistics tracking
- Custom CSS styling for improved UX

## Tech Stack

- **LangChain**: Framework for building LLM applications
- **Ollama**: Local LLM inference (Llama 3)
- **HuggingFace Embeddings**: BAAI/bge-small-en-v1.5 for document embeddings
- **Qdrant**: Vector database for semantic search (persistent storage)
- **Streamlit**: Web interface
- **PyPDF**: PDF document parsing

## Project Structure

```
pdf-rag-chatbot/
├── src/
│   ├── app.py            # Streamlit web interface
│   ├── core.py           # Core RAG pipeline functions
│   ├── config.py         # Configuration settings
│   ├── utils.py          # Utility functions
│   └── pipeline.py       # Command-line pipeline
├── data/
│   └── pdf/              # PDF storage directory
├── artifacts/
│   ├── vectorstore/      # Persistent Qdrant vector database
│   └── chunks.json       # Document chunks metadata
├── tests/                # Unit tests
├── Pipfile               # Python dependencies
└── README.md
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) installed and running
- Pipenv (install with `pip install pipenv`)

## Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd pdf-rag-chatbot
   ```

2. **Install dependencies**
   ```bash
   pipenv install
   pipenv shell
   ```

3. **Install and setup Ollama**
   ```bash
   # Install Ollama from https://ollama.ai
   # Then pull the Llama 3 model
   ollama pull llama3
   ```

4. **Verify installation**
   ```bash
   # Check if directories were created automatically
   ls -la data/pdf artifacts/
   ```

## Usage

### Quick Start

1. **Start the application**
   ```bash
   cd src
   streamlit run app.py
   ```

2. **Open your browser** to `http://localhost:8501`

3. **Upload documents**
   - Click "Upload PDFs" in the sidebar
   - Select one or more PDF files
   - Documents will be automatically indexed

4. **Ask questions**
   - Type your question in the chat input
   - View answers with source citations
   - Check performance metrics in the expandable section

### Features Walkthrough

**Document Management:**
- Upload PDFs (max 50MB per file)
- View all indexed documents with file sizes
- Refresh index to reprocess documents
- Clear index from memory

**Chat Interface:**
- ChatGPT-style conversation interface
- Persistent chat history during session
- Export chat history as JSON
- Clear chat history
- View statistics (documents, questions asked, messages)

**Performance Tracking:**
- Total query time
- Retrieval time
- Number of documents retrieved
- LLM processing time

### Command Line Usage

For batch processing or testing:

```bash
cd src
python pipeline.py
```

Edit the `query` variable in `pipeline.py` to test different questions.

## How It Works

1. **Document Loading**: PDFs are loaded from `data/pdf/` using PyPDFLoader with error handling
2. **Chunking**: Documents are split into chunks (1000 chars, 200 overlap) with RecursiveCharacterTextSplitter
3. **Embedding**: Text chunks are converted to vector embeddings using BAAI/bge-small-en-v1.5 model
4. **Vector Storage**: Embeddings are stored persistently in Qdrant database at `artifacts/vectorstore/`
5. **Retrieval**: Relevant chunks retrieved based on semantic similarity (top-k=4)
6. **Generation**: Llama 3 generates answers using retrieved context
7. **Citation**: Sources formatted with document names and page numbers

## Configuration

All settings are centralized in `src/config.py`. Key configurations:

### Model Settings
```python
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # Embedding model
LLM_MODEL = "llama3:latest"                  # LLM for generation
LLM_TEMPERATURE = 0                          # 0=deterministic, 1=creative
```

### Performance Settings
```python
EMBEDDING_DEVICE = "cpu"        # Change to "mps" for Mac M1/M2/M3, "cuda" for NVIDIA GPU
CHUNK_SIZE = 1000               # Size of text chunks
CHUNK_OVERLAP = 200             # Overlap between chunks
RETRIEVER_K = 4                 # Number of documents to retrieve per query
MAX_CHAT_HISTORY = 50           # Maximum chat messages in memory
MAX_FILE_SIZE_MB = 50           # Maximum PDF file size
```

### Paths
```python
PDF_FOLDER = PROJECT_ROOT / "data" / "pdf"
VECTORSTORE_PATH = PROJECT_ROOT / "artifacts" / "vectorstore"
```

### Switching Embedding Models

To use a different embedding model, edit `config.py`:

```python
# Options:
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Fast, good quality
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"                  # Better quality (default)
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"                   # Best quality, slower
```

After changing models, click "Refresh Index" in the app to reindex documents.

### GPU Acceleration

For faster query processing, enable GPU:

```python
# For Mac with M1/M2/M3 chip:
EMBEDDING_DEVICE = "mps"

# For NVIDIA GPU:
EMBEDDING_DEVICE = "cuda"
```

This can reduce query time from 20s to 2-3s.

## Architecture

### Core Components

**core.py** - Main RAG pipeline
- `load_pdfs()` - Load PDF documents with error handling
- `chunk_documents()` - Split documents into chunks
- `create_embeddings()` - Initialize embedding model
- `create_vectorstore()` - Create Qdrant vector database
- `load_or_create_vectorstore()` - Smart loading/creation with caching
- `remove_stale_lock()` - Handle Qdrant lock files
- `create_llm_chain()` - Setup LLM with prompt template
- `create_retrieval_chain_func()` - Combine retriever and LLM
- `query_with_timing()` - Execute queries with performance tracking
- `format_answer_with_citations()` - Format output with sources

**app.py** - Streamlit interface
- Session state management
- Document upload and management
- Chat interface with history
- Performance metrics display
- Export functionality

**config.py** - Centralized configuration
- Model settings
- Path configuration
- Performance tuning
- UI settings

**utils.py** - Helper utilities
- File hashing for change detection
- Directory management
- File size formatting

### Custom Exceptions

- `PDFLoadError` - Raised when PDF loading fails
- `VectorStoreError` - Raised when vector store operations fail

## Dependencies

Key packages (see `Pipfile` for complete list):

```
langchain                 # LLM application framework
langchain-ollama         # Ollama integration
langchain-qdrant         # Qdrant integration (recommended)
langchain-huggingface    # HuggingFace embeddings
langchain-community      # Community integrations
qdrant-client           # Qdrant vector database
streamlit               # Web interface
sentence-transformers   # Embedding models
```

## Troubleshooting

### Ollama connection issues
Ensure Ollama is running:
```bash
ollama serve
```

### Model not found
Pull the required model:
```bash
ollama pull llama3
```

### Qdrant "Storage folder already accessed" error
The app automatically removes stale lock files. If you still encounter this:
```bash
rm artifacts/vectorstore/.lock
```

### Slow query performance
- Enable GPU/MPS acceleration in `config.py` (EMBEDDING_DEVICE = "mps" or "cuda")
- Use a smaller/faster embedding model
- Reduce RETRIEVER_K value (fewer documents retrieved)

### Memory issues
- Reduce CHUNK_SIZE in `config.py`
- Process fewer PDFs at once
- Lower MAX_CHAT_HISTORY value

### PDF parsing errors
- Check PDF file is not corrupted
- Ensure PDF contains extractable text (not scanned images)
- Keep file size under MAX_FILE_SIZE_MB setting

### Streamlit errors
Always run from the src directory:
```bash
cd src
streamlit run app.py
```

## Performance Optimization

### Query Speed
- **CPU**: 15-20s per query
- **GPU (CUDA)**: 2-3s per query
- **MPS (Mac M1/M2/M3)**: 2-3s per query

### Indexing Speed
- Depends on number and size of PDFs
- First-time indexing: creates embeddings for all chunks
- Subsequent loads: instant (loads from disk)

### Recommendations
1. Use GPU/MPS for production use
2. Index documents once, reuse vectorstore
3. Use caching for repeated queries
4. Limit chat history size for memory efficiency

## Advanced Usage

### Running Tests
```bash
pytest tests/
```

### Logging
Log level can be adjusted in `config.py`:
```python
LOG_LEVEL = "DEBUG"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
```

View logs in console output during execution.

### Custom System Prompts
Edit `SYSTEM_PROMPT` in `config.py` to modify how the AI responds.

## Recent Improvements

- Persistent vector storage (index saved to disk)
- Automatic lock file cleanup
- Chat history with export functionality
- Performance metrics tracking
- GPU/MPS acceleration support
- Better error handling and logging
- Centralized configuration management
- Type hints and comprehensive docstrings
- Custom exceptions for better error handling
- File size validation and statistics

## Future Enhancements

- Hybrid search (vector + BM25 keyword search)
- Reranking for improved result quality
- Support for more document formats (DOCX, TXT, Markdown)
- Multi-modal support (tables and images from PDFs)
- User authentication and multi-tenancy
- Docker containerization
- FastAPI REST API endpoint
- Automatic incremental indexing
- Query result caching
- Semantic chunking strategies
