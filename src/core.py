import json
import logging
import re
import time
from operator import itemgetter
from pathlib import Path
from typing import Dict, List, Literal, Sequence, Tuple
from urllib.parse import quote

from rank_bm25 import BM25Okapi
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnablePassthrough,
)

from config import (
    PDF_FOLDER, DOCS_FOLDER, VECTORSTORE_PATH, CHUNKS_PATH, COLLECTION_NAME,
    EMBEDDING_MODEL, EMBEDDING_DEVICE, NORMALIZE_EMBEDDINGS,
    LLM_MODEL, LLM_TEMPERATURE, CHUNK_SIZE, CHUNK_OVERLAP,
    RETRIEVER_K, SYSTEM_PROMPT, LOG_LEVEL, LOG_FORMAT,
    RETRIEVAL_MODE, HYBRID_RETRIEVER_K, RERANKER_MODEL
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)
RetrievalMode = Literal["naive", "hybrid", "hybrid_rerank"]
_reranker_cache = {}

def remove_stale_lock(location: Path) -> None:
    """Remove a stale local Qdrant lock file."""
    if location and str(location) != ":memory:":
        lock_file = location / ".lock"
        if lock_file.exists():
            try:
                lock_file.unlink()
                logger.debug(f"Removed stale lock file: {lock_file}")
            except OSError as exc:
                logger.warning("Could not remove lock file: %s", exc)
class PDFLoadError(Exception):
    """Raised when PDF loading fails."""
    pass


class MarkdownLoadError(Exception):
    """Raised when Markdown loading fails."""

    pass


class VectorStoreError(Exception):
    """Raised when vector store operations fail."""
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


def _clean_markdown(text: str) -> str:
    """Remove common repository decoration before Markdown is chunked."""
    text = re.sub(r"<details\b[^>]*>.*?</details>", "", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"^\s*\[[^\]]+\]\([^)]*\)\s*$", "", text, flags=re.M)
    text = re.sub(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*$", "", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _heading_path(metadata: Dict) -> str:
    headings = [
        str(value).strip()
        for key, value in sorted(metadata.items())
        if key.lower().startswith("header ") and value
    ]
    return " / ".join(headings)


def _source_metadata(path: Path, docs_root: Path) -> Dict[str, str]:
    relative_path = path.relative_to(docs_root)
    repo = relative_path.parts[0] if len(relative_path.parts) > 1 else "docs"
    path_parts = relative_path.parts[2:] if len(relative_path.parts) > 2 else ()
    file_path = Path(*path_parts).as_posix()
    sources_path = docs_root / "SOURCES.json"
    commits: Dict[str, str] = {}
    if sources_path.exists():
        try:
            commits = json.loads(sources_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read %s: %s", sources_path, exc)
    commit = commits.get(repo, "main")
    encoded_path = quote(file_path, safe="/")
    return {
        "source_type": "markdown",
        "repo": repo,
        "file_path": file_path,
        "commit": commit,
        "github_url": f"https://github.com/{'NVIDIA/' if repo == 'tensorrt-llm' else 'triton-inference-server/'}{('server' if repo == 'triton' else repo)}/blob/{commit}/docs/{encoded_path}",
        "source": str(path),
    }


def load_markdown_docs(folder_path: Path = DOCS_FOLDER) -> List[Document]:
    """Load and clean Markdown files from fetched repository documentation."""
    markdown_paths = sorted(folder_path.rglob("*.md"))
    if not markdown_paths:
        raise MarkdownLoadError(
            f"No Markdown files found in {folder_path}. Run scripts/fetch_docs.py first."
        )

    docs: List[Document] = []
    for path in markdown_paths:
        if path.is_symlink() and not path.exists():
            logger.warning("Skipping broken Markdown symlink: %s", path)
            continue
        try:
            text = _clean_markdown(path.read_text(encoding="utf-8"))
            if text:
                docs.append(Document(page_content=text, metadata=_source_metadata(path, folder_path)))
        except (OSError, UnicodeError) as exc:
            logger.error("Failed to load %s: %s", path, exc)

    if not docs:
        raise MarkdownLoadError("All Markdown files failed to load")
    logger.info("Successfully loaded %d Markdown files", len(docs))
    return docs


def load_documents(
    pdf_folder: Path = PDF_FOLDER,
    docs_folder: Path = DOCS_FOLDER,
) -> List[Document]:
    """Load available PDFs and fetched Markdown documentation."""
    docs: List[Document] = []
    if list(pdf_folder.glob("*.pdf")):
        docs.extend(load_pdfs(pdf_folder))
    if list(docs_folder.rglob("*.md")):
        docs.extend(load_markdown_docs(docs_folder))
    if not docs:
        raise PDFLoadError(f"No PDF or Markdown documents found in {pdf_folder} or {docs_folder}")
    return docs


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
    
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
        ],
        strip_headers=False,
    )
    section_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks: List[Document] = []
    for doc in docs:
        if doc.metadata.get("source_type") != "markdown":
            chunks.extend(section_splitter.split_documents([doc]))
            continue
        sections = markdown_splitter.split_text(doc.page_content)
        for section in sections:
            metadata = {**doc.metadata, **section.metadata}
            metadata["heading_path"] = _heading_path(section.metadata)
            chunks.extend(
                section_splitter.split_documents(
                    [Document(page_content=section.page_content, metadata=metadata)]
                )
            )
    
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
    collection_name: str = COLLECTION_NAME,
    force_recreate: bool = False,
) -> QdrantVectorStore:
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
        logger.info("Creating vector store with %d chunks", len(chunks))
        location.mkdir(parents=True, exist_ok=True)
        remove_stale_lock(location)
        client = QdrantClient(path=str(location))
        if client.collection_exists(collection_name):
            if not force_recreate:
                return QdrantVectorStore(
                    client=client,
                    collection_name=collection_name,
                    embedding=embedding_model,
                )
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=len(embedding_model.embed_query("sample text")),
                distance=Distance.COSINE,
            ),
        )
        qdrant = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embedding_model,
        )
        qdrant.add_documents(documents=chunks)
        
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
) -> QdrantVectorStore:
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
    if not force_reindex:
        logger.info(f"Loading existing vector store from {vectorstore_path}")
        try:
            remove_stale_lock(vectorstore_path)
            client = QdrantClient(path=str(vectorstore_path))
            if not client.collection_exists(collection_name):
                raise VectorStoreError(f"Collection does not exist: {collection_name}")
            qdrant = QdrantVectorStore(
                client=client,
                collection_name=collection_name,
                embedding=embedding_model,
            )
            logger.info("Vector store loaded successfully")
            return qdrant
        except Exception as e:
            logger.warning(f"Failed to load existing store: {e}. Creating new one.")
    
    logger.info("Creating new vector store")
    docs = load_documents(folder_path, DOCS_FOLDER)
    chunks = chunk_documents(docs)
    qdrant = create_vectorstore(
        chunks=chunks,
        embedding_model=embedding_model,
        location=vectorstore_path,
        collection_name=collection_name,
        force_recreate=force_reindex,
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


def get_markdown_files(folder_path: Path = DOCS_FOLDER) -> List[str]:
    """Return Markdown paths relative to the fetched docs directory."""
    if not folder_path.exists():
        return []
    return [path.relative_to(folder_path).as_posix() for path in folder_path.rglob("*.md")]


def load_chunk_artifact(path: Path = CHUNKS_PATH) -> List[Document]:
    """Load the chunk documents used to build the vector index."""
    if not path.exists():
        raise VectorStoreError(f"Chunk artifact does not exist: {path}")
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
        return [
            Document(page_content=record["text"], metadata=record["metadata"])
            for record in records
        ]
    except (OSError, UnicodeError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise VectorStoreError(f"Could not load chunk artifact {path}: {exc}") from exc


def _document_key(document: Document) -> str:
    metadata = document.metadata
    return "|".join(
        str(metadata.get(key, document.page_content))
        for key in ("source", "repo", "file_path", "page", "heading_path")
    ) + f"|{document.page_content}"


def _rrf_merge(
    ranked_lists: Sequence[Sequence[Document]],
    limit: int,
    constant: int = 60,
) -> List[Document]:
    scores: Dict[str, float] = {}
    documents: Dict[str, Document] = {}
    for ranked_documents in ranked_lists:
        for rank, document in enumerate(ranked_documents, start=1):
            key = _document_key(document)
            scores[key] = scores.get(key, 0.0) + 1 / (constant + rank)
            documents[key] = document
    ranked_keys = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in ranked_keys[:limit]]


def _rerank_documents(
    query: str,
    documents: Sequence[Document],
    limit: int,
) -> List[Document]:
    from sentence_transformers import CrossEncoder

    reranker = _reranker_cache.get(RERANKER_MODEL)
    if reranker is None:
        logger.info("Loading reranker model: %s", RERANKER_MODEL)
        reranker = CrossEncoder(RERANKER_MODEL)
        _reranker_cache[RERANKER_MODEL] = reranker
    scores = reranker.predict(
        [(query, document.page_content) for document in documents]
    )
    ranked = sorted(zip(scores, documents), key=lambda pair: pair[0], reverse=True)
    return [document for _, document in ranked[:limit]]


def create_retriever(
    qdrant: QdrantVectorStore,
    chunks: Sequence[Document],
    mode: RetrievalMode = RETRIEVAL_MODE,
    retriever_k: int = RETRIEVER_K,
) -> Runnable:
    """Create a vector, hybrid, or hybrid-reranked retriever."""
    if mode not in {"naive", "hybrid", "hybrid_rerank"}:
        raise ValueError(f"Unsupported retrieval mode: {mode}")
    vector_retriever = qdrant.as_retriever(
        search_kwargs={"k": retriever_k if mode == "naive" else HYBRID_RETRIEVER_K}
    )
    if mode == "naive":
        return vector_retriever

    tokenized_chunks = [document.page_content.lower().split() for document in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    bm25_documents = list(chunks)

    def retrieve(query: str) -> List[Document]:
        vector_documents = vector_retriever.invoke(query)
        scores = bm25.get_scores(query.lower().split())
        bm25_documents_ranked = [
            document
            for _, document in sorted(
                zip(scores, bm25_documents), key=lambda pair: pair[0], reverse=True
            )[:HYBRID_RETRIEVER_K]
        ]
        merged = _rrf_merge(
            [vector_documents, bm25_documents_ranked],
            limit=HYBRID_RETRIEVER_K,
        )
        if mode == "hybrid_rerank":
            return _rerank_documents(query, merged, retriever_k)
        return merged[:retriever_k]

    return RunnableLambda(retrieve)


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

def create_chat_model(
    model_name: str = LLM_MODEL,
    temperature: float = LLM_TEMPERATURE,
) -> ChatOllama:
    """Create the shared chat model used by answer-generation chains."""
    logger.info(f"Creating chat model (model={model_name}, temp={temperature})")
    return ChatOllama(model=model_name, temperature=temperature)


def create_llm_chain(
    model_name: str = LLM_MODEL,
    temperature: float = LLM_TEMPERATURE,
    llm: Runnable | None = None,
) -> Runnable:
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
                   "If you're unsure, say you don't know. Cite the source file and section."),
        ("human", "{input}\n\nContext:\n{context}")
    ])
    
    chat_model = llm or ChatOllama(model=model_name, temperature=temperature)
    doc_chain = prompt | chat_model | StrOutputParser()
    
    logger.info("LLM chain created successfully")
    return doc_chain

def create_retrieval_chain_func(
    qdrant: QdrantVectorStore,
    doc_chain: Runnable,
    retriever_k: int = RETRIEVER_K,
    mode: RetrievalMode = RETRIEVAL_MODE,
    chunks: Sequence[Document] | None = None,
) -> Runnable:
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
    
    if mode == "naive":
        retriever = create_retriever(qdrant, [], mode, retriever_k)
    else:
        retriever = create_retriever(
            qdrant,
            chunks if chunks is not None else load_chunk_artifact(),
            mode,
            retriever_k,
        )
    format_context = RunnableLambda(
        lambda documents: "\n\n".join(document.page_content for document in documents)
    )
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("input") | retriever
        ).assign(
            answer={
                "input": itemgetter("input"),
                "context": itemgetter("context") | format_context,
            }
            | doc_chain
        )
    )
    
    logger.info("Retrieval chain created successfully")
    return retrieval_chain

def query_with_timing(
    retrieval_chain: Runnable,
    query: str
) -> Tuple[Dict, Dict]:
    """
    Execute query and return result with detailed timing information.
    """
    logger.info(f"Processing query: '{query[:50]}...'")
    
    timings = {}
    start_total = time.time()
    
    try:
        start_retrieval = time.time()
        result = retrieval_chain.invoke({"input": query})
        end_retrieval = time.time()
        
        timings['retrieval_time'] = end_retrieval - start_retrieval
        timings['total_time'] = end_retrieval - start_total
        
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

def format_answer_with_citations(result: Dict) -> Dict[str, object]:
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
    
    citations = []
    seen = set()
    
    for doc in context_docs:
        metadata = doc.metadata
        source = Path(metadata.get('source', 'Unknown')).name
        page = metadata.get('page')
        heading = metadata.get("heading_path")
        url = metadata.get("github_url")
        citation_key = f"{url or source}_{page}_{heading}"
        
        if citation_key not in seen:
            if url:
                label = f"{source} — {heading or 'Documentation'}"
                citations.append(f"[{label}]({url})")
            else:
                citations.append(f"{source}, page {page if page is not None else '?'}")
            seen.add(citation_key)
    
    return {
        "answer_text": answer_text,
        "sources_text": citations
    }
