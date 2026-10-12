"""Configuration settings for the document RAG chatbot."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()

PDF_FOLDER = PROJECT_ROOT / "data" / "pdf"
DOCS_FOLDER = PROJECT_ROOT / "data" / "docs"
ARTIFACTS_FOLDER = PROJECT_ROOT / "artifacts"
VECTORSTORE_PATH = ARTIFACTS_FOLDER / "vectorstore"
CHUNKS_PATH = ARTIFACTS_FOLDER / "chunks.json"

PDF_FOLDER.mkdir(parents=True, exist_ok=True)
DOCS_FOLDER.mkdir(parents=True, exist_ok=True)
ARTIFACTS_FOLDER.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "llama3:latest"
LLM_TEMPERATURE = 0

EMBEDDING_DEVICE = "cpu"
NORMALIZE_EMBEDDINGS = True

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

COLLECTION_NAME = "docs"
RETRIEVER_K = 4
RETRIEVAL_MODE = "naive"
HYBRID_RETRIEVER_K = 20
RERANKER_MODEL = "BAAI/bge-reranker-base"

MAX_CHAT_HISTORY = 50
MAX_FILE_SIZE_MB = 50

APP_TITLE = "PDF RAG Chatbot"
APP_ICON = "robot"
THEME_COLOR = "#FF4B4B"  # Streamlit red

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context from PDF documents.

Instructions:
- Only use information from the provided context
- If the answer is not in the context, say "I don't have enough information to answer that question"
- Always cite the specific page numbers and document names
- Be concise but thorough in your responses
- If you're uncertain, acknowledge it

Context: {context}

Question: {input}"""

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
