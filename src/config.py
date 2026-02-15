"""
Configuration settings for PDF RAG Chatbot
"""
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Paths
PDF_FOLDER = PROJECT_ROOT / "data" / "pdf"
ARTIFACTS_FOLDER = PROJECT_ROOT / "artifacts"
VECTORSTORE_PATH = ARTIFACTS_FOLDER / "vectorstore"
CHUNKS_PATH = ARTIFACTS_FOLDER / "chunks.json"

# Ensure directories exist
PDF_FOLDER.mkdir(parents=True, exist_ok=True)
ARTIFACTS_FOLDER.mkdir(parents=True, exist_ok=True)

# Model Configuration
# EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "llama3:latest"
LLM_TEMPERATURE = 0

# Embedding Settings
EMBEDDING_DEVICE = "cpu"  # Change to "cuda" if you have GPU
NORMALIZE_EMBEDDINGS = True

# Text Splitting Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Vector Store Configuration
COLLECTION_NAME = "docs"
RETRIEVER_K = 4  # Number of documents to retrieve

# Performance Settings
MAX_CHAT_HISTORY = 50  # Maximum chat messages to keep in memory
MAX_FILE_SIZE_MB = 50  # Maximum PDF file size in MB

# UI Configuration
APP_TITLE = "PDF RAG Chatbot"
APP_ICON = "robot"
THEME_COLOR = "#FF4B4B"  # Streamlit red

# System Prompts
SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context from PDF documents.

Instructions:
- Only use information from the provided context
- If the answer is not in the context, say "I don't have enough information to answer that question"
- Always cite the specific page numbers and document names
- Be concise but thorough in your responses
- If you're uncertain, acknowledge it

Context: {context}

Question: {input}"""

# Logging Configuration
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
