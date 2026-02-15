import json
import logging
import time
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from glob import glob

from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain

from config import (
    PDF_FOLDER, VECTORSTORE_PATH, CHUNKS_PATH, COLLECTION_NAME,
    EMBEDDING_MODEL, EMBEDDING_DEVICE, NORMALIZE_EMBEDDINGS,
    LLM_MODEL, LLM_TEMPERATURE, CHUNK_SIZE, CHUNK_OVERLAP,
    RETRIEVER_K, SYSTEM_PROMPT, LOG_LEVEL, LOG_FORMAT
)

# Configure logging
logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

def remove_stale_lock(location: Path) -> None:
    """Remove stale .lock file to prevent access errors"""
    if location and str(location) != ":memory:":
        lock_file = location / ".lock"
        if lock_file.exists():
            try:
                lock_file.unlink()
                logger.debug(f"Removed stale lock file: {lock_file}")
            except Exception as e:
                logger.warning(f"Could not remove lock file: {e}")
class PDFLoadError(Exception):
    """Raised when PDF loading fails"""
    pass
class VectorStoreError(Exception):
    """Raised when vector store operations fail"""
    pass

def load_pdfs(folder_path: Path = PDF_FOLDER) -> List[Document]:
    """
    Load all PDFs from the specified folder.
    
    Args:
        folder_path: Path to folder containing PDF files
        
    Returns:
        List of Document objects
        
    Raises:
        PDFLoadError: If no PDFs found or loading fails
    """
    try:
        pdf_paths = list(folder_path.glob("*.pdf"))
        
        if not pdf_paths:
            raise PDFLoadError(f"No PDF files found in {folder_path}")
        
        logger.info(f"Found {len(pdf_paths)} PDF files in {folder_path}")
        
        docs = []
        for path in pdf_paths:
            try:
                loader = PyPDFLoader(file_path=str(path))
                docs.extend(loader.load())
                logger.debug(f"Loaded {path.name}")
            except Exception as e:
                logger.error(f"Failed to load {path.name}: {e}")
                continue
        
        if not docs:
            raise PDFLoadError("All PDF files failed to load")
        
        logger.info(f"Successfully loaded {len(docs)} document pages")
        return docs
    
    except Exception as e:
        logger.error(f"PDF loading failed: {e}")
        raise PDFLoadError(f"Failed to load PDFs: {e}")


def chunk_documents(
    docs: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    save_artifacts: bool = True
) -> List[Document]:
    """
    Split documents into smaller chunks for better retrieval.
    
    Args:
        docs: List of documents to chunk
        chunk_size: Maximum size of each chunk
        chunk_overlap: Overlap between consecutive chunks
        save_artifacts: Whether to save chunks to JSON file
        
    Returns:
        List of chunked documents
    """
    logger.info(f"Chunking {len(docs)} documents (size={chunk_size}, overlap={chunk_overlap})")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    
    logger.info(f"Created {len(chunks)} chunks")
    
    if save_artifacts:
        try:
            CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
            chunks_json = [
                {"text": chunk.page_content, "metadata": chunk.metadata}
                for chunk in chunks
            ]
            with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
                json.dump(chunks_json, f, ensure_ascii=False, indent=2)
            logger.debug(f"Saved {len(chunks_json)} chunks to {CHUNKS_PATH}")
        except Exception as e:
            logger.warning(f"Failed to save chunks to file: {e}")
    
    return chunks

_embedding_model_cache = None

def create_embeddings(
    model_name: str = EMBEDDING_MODEL,
    device: str = EMBEDDING_DEVICE
) -> HuggingFaceEmbeddings:
    """
    Create and return embedding model.
    
    Args:
        model_name: HuggingFace model identifier
        device: Device to run model on ('cpu' or 'cuda')
        
    Returns:
        Configured embedding model
    """
    global _embedding_model_cache
    if _embedding_model_cache is not None:
        logger.info("Using cached embedding model")
        return _embedding_model_cache
    logger.info(f"Creating embedding model: {model_name} on {device}")
    
    model_kwargs = {'device': device}
    encode_kwargs = {'normalize_embeddings': NORMALIZE_EMBEDDINGS}
    
    _embedding_model_cache = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    logger.info("Embedding model created successfully")
    return _embedding_model_cache


def create_vectorstore(
    chunks: List[Document],
    embedding_model: HuggingFaceEmbeddings,
    location: Path = VECTORSTORE_PATH,
    collection_name: str = COLLECTION_NAME
) -> Qdrant:
    """
    Create Qdrant vector store from document chunks.
    
    Args:
        chunks: List of document chunks
        embedding_model: Embedding model for vectorization
        location: Path to store vector database
        collection_name: Name of the collection
        
    Returns:
        Configured Qdrant vector store
        
    Raises:
        VectorStoreError: If vector store creation fails
    """
    try:
        logger.info(f"Creating vector store with {len(chunks)} chunks")
        location.mkdir(parents=True, exist_ok=True)
        remove_stale_lock(location)
        qdrant = Qdrant.from_documents(
            documents=chunks,
            embedding=embedding_model,
            path=str(location),
            collection_name=collection_name,
            force_recreate=False
        )
        
        logger.info("Vector store created successfully")
        return qdrant
    
    except Exception as e:
        logger.error(f"Vector store creation failed: {e}")
        raise VectorStoreError(f"Failed to create vector store: {e}")

def load_or_create_vectorstore(
    folder_path: Path = PDF_FOLDER,
    vectorstore_path: Path = VECTORSTORE_PATH,
    collection_name: str = COLLECTION_NAME,
    force_reindex: bool = False
) -> Qdrant:
    """
    Load existing vector store or create new one from PDFs.
    
    Args:
        folder_path: Path to PDF folder
        vectorstore_path: Path to vector store
        collection_name: Collection name
        force_reindex: Force recreation even if store exists
        
    Returns:
        Qdrant vector store
        
    Raises:
        VectorStoreError: If loading/creation fails
    """
    logger.info(f"Loading/creating vector store (force_reindex={force_reindex})")
    
    embedding_model = create_embeddings()
    collection_path = vectorstore_path / "collection" / collection_name
    
    # Try to load existing store
    if collection_path.exists() and not force_reindex:
        logger.info(f"Loading existing vector store from {vectorstore_path}")
        try:
            remove_stale_lock(vectorstore_path)
            client = QdrantClient(path=str(vectorstore_path))
            qdrant = Qdrant(
                client=client,
                collection_name=collection_name,
                embeddings=embedding_model
            )
            logger.info("Vector store loaded successfully")
            return qdrant
        except Exception as e:
            logger.warning(f"Failed to load existing store: {e}. Creating new one.")
    
    # Create new vector store
    logger.info("Creating new vector store")
    docs = load_pdfs(folder_path)
    chunks = chunk_documents(docs)
    qdrant = create_vectorstore(
        chunks=chunks,
        embedding_model=embedding_model,
        location=vectorstore_path,
        collection_name=collection_name
    )
    
    return qdrant

def get_pdf_files(folder_path: Path = PDF_FOLDER) -> List[str]:
    """
    Get list of PDF filenames in folder.
    
    Args:
        folder_path: Path to search for PDFs
        
    Returns:
        List of PDF filenames
    """
    if not folder_path.exists():
        return []
    return [f.name for f in folder_path.glob("*.pdf")]


def save_uploaded_files(uploaded_files, folder_path: Path = PDF_FOLDER) -> int:
    """
    Save uploaded files to folder.
    
    Args:
        uploaded_files: List of uploaded file objects
        folder_path: Destination folder
        
    Returns:
        Number of files saved
    """
    folder_path.mkdir(parents=True, exist_ok=True)
    
    saved_count = 0
    for uploaded_file in uploaded_files:
        try:
            save_path = folder_path / uploaded_file.name
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            saved_count += 1
            logger.debug(f"Saved {uploaded_file.name}")
        except Exception as e:
            logger.error(f"Failed to save {uploaded_file.name}: {e}")
    
    logger.info(f"Saved {saved_count}/{len(uploaded_files)} files")
    return saved_count

def create_llm_chain(
    model_name: str = LLM_MODEL,
    temperature: float = LLM_TEMPERATURE
) -> create_stuff_documents_chain:
    """
    Create LLM chain for document-based question answering.
    
    Args:
        model_name: Name of the LLM model
        temperature: Sampling temperature (0 = deterministic)
        
    Returns:
        Configured document chain
    """
    logger.info(f"Creating LLM chain (model={model_name}, temp={temperature})")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an assistant who answers questions using only the provided context. "
                   "If you're unsure, say you don't know. Cite page and document."),
        ("human", "{input}\n\nContext:\n{context}")
    ])
    
    llm = ChatOllama(model=model_name, temperature=temperature)
    doc_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    
    logger.info("LLM chain created successfully")
    return doc_chain

def create_retrieval_chain_func(
    qdrant: Qdrant,
    doc_chain: create_stuff_documents_chain,
    retriever_k: int = RETRIEVER_K
) -> create_retrieval_chain:
    """
    Create retrieval chain using Qdrant vector store.
    
    Args:
        qdrant: Qdrant vector store
        doc_chain: Document processing chain
        retriever_k: Number of documents to retrieve
        
    Returns:
        Configured retrieval chain
    """
    logger.info(f"Creating retrieval chain (k={retriever_k})")
    
    retriever = qdrant.as_retriever(search_kwargs={"k": retriever_k})
    retrieval_chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=doc_chain
    )
    
    logger.info("Retrieval chain created successfully")
    return retrieval_chain

def query_with_timing(
    retrieval_chain: create_retrieval_chain,
    query: str
) -> Tuple[Dict, Dict]:
    """
    Execute query and return result with detailed timing information.
    """
    logger.info(f"Processing query: '{query[:50]}...'")
    
    timings = {}
    start_total = time.time()
    
    # Time embedding
    start_embed = time.time()
    # Embedding happens inside retrieval_chain.invoke()
    try:
        start_retrieval = time.time()
        result = retrieval_chain.invoke({"input": query})
        end_retrieval = time.time()
        
        timings['retrieval_time'] = end_retrieval - start_retrieval
        timings['total_time'] = end_retrieval - start_total
        
        # Estimate LLM time (rough)
        timings['llm_time'] = timings['total_time'] - timings['retrieval_time']
        
        logger.info(
            f"Query completed in {timings['total_time']:.2f}s "
            f"(retrieval: {timings['retrieval_time']:.2f}s, "
            f"llm: {timings['llm_time']:.2f}s, "
            f"docs: {len(result.get('context', []))})"
        )
        
        return result, timings
    
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise

def format_answer_with_citations(result: Dict) -> str:
    """
    Format answer with proper citations from source documents.
    
    Args:
        result: Query result dictionary containing answer and context
        
    Returns:
        Formatted answer string with citations
    """
    answer_text = result.get('answer', 'No answer generated')
    context_docs = result.get('context', [])
    
    if not context_docs:
        return answer_text
    
    # Extract unique citations
    citations = []
    seen = set()
    
    for doc in context_docs:
        metadata = doc.metadata
        source = Path(metadata.get('source', 'Unknown')).name
        page = metadata.get('page', '?')
        citation_key = f"{source}_{page}"
        
        if citation_key not in seen:
            citations.append(f"{source}, page {page}")
            seen.add(citation_key)
    
    return {
        "answer_text": answer_text,
        "sources_text": citations
    }
    # if citations:
    #     sources_text = "\n\n**Sources:**\n" + "\n".join(
    #         f"{i+1}. {c}" for i, c in enumerate(citations)
    #     )
    #     return answer_text + sources_text
    
    # return answer_text
