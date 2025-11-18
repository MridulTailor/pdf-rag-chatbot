# PDF RAG Chatbot 📚🤖

A Retrieval-Augmented Generation (RAG) chatbot that allows you to upload PDF documents and ask questions about their content. The system uses vector embeddings and semantic search to retrieve relevant information and generates answers with citations.

## Features

- 📄 Upload and process multiple PDF documents
- 🔍 Semantic search using HuggingFace embeddings
- 💬 Question answering with Llama 3 via Ollama
- 📌 Automatic citation of sources (page numbers and document names)
- 🌐 Interactive web interface built with Streamlit
- 🧠 In-memory vector storage with Qdrant

## Tech Stack

- **LangChain**: Framework for building LLM applications
- **Ollama**: Local LLM inference (Llama 3)
- **HuggingFace Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` for document embeddings
- **Qdrant**: Vector database for semantic search
- **Streamlit**: Web interface
- **PyPDF**: PDF document parsing

## Project Structure

```
pdf-rag-chatbot/
├── src/
│   ├── core.py           # Core RAG pipeline functions
│   ├── app.py            # Streamlit web interface
│   └── pipeline.py       # Command-line pipeline
├── data/
│   └── pdf/              # PDF storage directory (create this folder)
├── artifacts/            # Auto-generated folder for chunks
│   └── chunks.json       # Document chunks metadata
├── Pipfile               # Python dependencies
├── Pipfile.lock          # Locked dependencies
└── README.md
```

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai) installed and running
- Pipenv (install with `pip install pipenv`)

## Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd pdf-rag-chatbot
   ```

2. **Install dependencies with Pipenv**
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

4. **Create necessary directories**
   ```bash
   mkdir -p data/pdf
   ```

## Usage

### Web Interface (Streamlit)

1. Navigate to the source directory:
   ```bash
   cd src
   ```

2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

3. Open your browser to `http://localhost:8501`

4. **Using the interface:**
   - Upload PDFs using the file uploader in the sidebar
   - Select which PDFs you want to query using the checkboxes
   - Type your question in the text input
   - Click "Submit" to get answers with citations

### Command Line (Pipeline)

Run the pipeline script directly:

```bash
cd src
python pipeline.py
```

**Note**: Edit the `query` variable in `pipeline.py` to ask different questions.

## How It Works

1. **Document Loading**: PDFs are loaded from the `data/pdf/` directory using `PyPDFLoader`
2. **Chunking**: Documents are split into smaller chunks with `RecursiveCharacterTextSplitter`
3. **Embedding**: Text chunks are converted to 384-dimensional vector embeddings using HuggingFace's `all-MiniLM-L6-v2` model
4. **Vector Storage**: Embeddings are stored in Qdrant's in-memory vector database
5. **Retrieval**: Relevant chunks are retrieved based on semantic similarity to the query
6. **Generation**: Llama 3 generates answers using the retrieved context
7. **Citation**: Sources are formatted with document names and page numbers

## Configuration

You can customize the following parameters in `core.py`:

### Embedding Model
```python
def create_embeddings(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu"  # Change to "cuda" if you have GPU
)
```

### LLM Model
```python
def create_llm_chain(
    model_name: str = "llama3:latest",  # Try "llama3:70b" for better quality
    temperature: float = 0  # 0 = deterministic, 1 = creative
)
```

### Chunking Strategy
```python
def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # Add these parameters
        chunk_overlap=200
    )
```

### Vector Store Location
```python
def create_vectorstore(
    location: str = ":memory:",  # Change to "./qdrant_db" to persist
    collection_name: str = "docs"
)
```

## Key Functions

| Function | Description |
|----------|-------------|
| `load_pdfs()` | Load PDF documents from directory |
| `chunk_documents()` | Split documents into chunks |
| `create_embeddings()` | Initialize embedding model |
| `create_vectorstore()` | Create Qdrant vector database |
| `create_llm_chain()` | Setup LLM with prompt template |
| `create_retrieval_chain_func()` | Combine retriever and LLM |
| `format_answer_with_citations()` | Format output with sources |

## Dependencies

See `Pipfile` for the complete list. Key packages:

- `langchain` - LLM application framework
- `langchain-ollama` - Ollama integration
- `langchain-huggingface` - HuggingFace embeddings
- `langchain-community` - Community integrations (PyPDF, Qdrant)
- `qdrant-client` - Qdrant vector database client
- `streamlit` - Web interface
- `sentence-transformers` - Embedding models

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

### Memory issues
- Reduce chunk size in `chunk_documents()`
- Use a smaller embedding model
- Process fewer PDFs at once

### Streamlit errors
Run with the correct command:
```bash
streamlit run app.py
```

### PDF folder not found
Create the directory:
```bash
mkdir -p data/pdf
```

## Future Enhancements

- [ ] Persistent vector storage (save to disk)
- [ ] Chat history and conversation memory
- [ ] Support for more document formats (DOCX, TXT, Markdown)
- [ ] Advanced filtering by specific PDFs
- [ ] Export chat transcripts
- [ ] Docker containerization
- [ ] API endpoint with FastAPI
