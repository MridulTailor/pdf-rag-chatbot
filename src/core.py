import os
import json
from glob import glob
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain


def load_pdfs(folder_path: str = "../data/pdf") -> list[Document]:
    """Load all PDFs from folder and return list of Documents"""
    pdf_paths = glob(os.path.join(folder_path, "*.pdf"))
    print(f"[DEBUG] Found {len(pdf_paths)} PDF files in {folder_path}")
    docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(file_path=path)
        docs.extend(loader.load())
    print(f"[DEBUG] Completed PDF loading. Loaded {len(docs)} documents.")
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into smaller chunks"""
    print(f"[DEBUG] Splitting {len(docs)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter()
    chunks = splitter.split_documents(docs)
    os.makedirs("../artifacts", exist_ok=True)

    # Save chunk metadata
    chunks_json = [{"text": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks]
    with open("../artifacts/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks_json, f, ensure_ascii=False, indent=2)
    print(f"[DEBUG] Completed chunking. Saved {len(chunks_json)} chunks to ../artifacts/chunks.json")
    return chunks


def create_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                      device: str = "cpu") -> HuggingFaceEmbeddings:
    """Create and return embedding model"""
    print(f"[DEBUG] Creating embedding model: {model_name} on device: {device}")
    model_kwargs = {'device': device}
    encode_kwargs = {'normalize_embeddings': True} # normalized embeddings coz wanted to use IndexFlatIP
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    print(f"[DEBUG] Embedding model created.")
    return embedding_model


def create_vectorstore(chunks: list[Document], embedding_model: HuggingFaceEmbeddings,
                       location: str = ":memory:", collection_name: str = "docs") -> Qdrant:
    """Create Qdrant vector store from chunks"""
    #no need for this snippet as we are using in the Qdrant.from_documents
    # chunk_texts = [chunk.page_content for chunk in chunks] #used this instead of only chunks because of .replace() issue
    # embeddings = embedding_model.embed_documents(chunk_texts)
    # print(f"Generated {len(embeddings)} embeddings.")
    # print(f"The dimension of each embedding vector is: {len(embeddings[0])}")
    print(f"[DEBUG] Creating Qdrant vectorstore with {len(chunks)} chunks. Location: {location}, Collection: {collection_name}")
    client = QdrantClient(location)
    qdrant = Qdrant.from_documents(
        documents=chunks,
        embedding=embedding_model,
        location=location, # or path to persist
        collection_name=collection_name
    )
    print(f"[DEBUG] Vectorstore created.")
    return qdrant


def create_llm_chain(model_name: str = "llama3:latest", temperature: float = 0) -> create_stuff_documents_chain:
    """Create LLM chain for document retrieval"""
    print(f"[DEBUG] Creating LLM chain with model: {model_name}, temperature: {temperature}")
    system_prompt = (
        "You are an assistant who answers questions using only the provided context. "
        "If you're unsure, say you don't know. Cite page and document."
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}\n\nContext:\n{context}")
    ])
    llm = ChatOllama(model=model_name, temperature=temperature)
    doc_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    print(f"[DEBUG] LLM chain created.")
    return doc_chain

#basic retriever for debugging
# retriever = qdrant.as_retriever()
# query = "What is the maximum number of hours a 15-year-old can work on a school day?"
# relevant_docs = retriever.invoke(query)

# print(f"Found {len(relevant_docs)} relevant documents for the query: '{query}'\n")
# for i, doc in enumerate(relevant_docs):
#     print(f"--- Document {i+1} ---\n")
#     print(doc.page_content)
#     print("\n")

def create_retrieval_chain_func(qdrant: Qdrant, doc_chain: create_stuff_documents_chain):
    """Create retrieval chain using Qdrant vector store"""
    print(f"[DEBUG] Creating retrieval chain...")
    retrieval_chain = create_retrieval_chain(retriever=qdrant.as_retriever(), combine_docs_chain=doc_chain)
    print(f"[DEBUG] Retrieval chain created.")
    return retrieval_chain


def format_answer_with_citations(result: dict) -> str:
    """Combine answer with citations from source documents"""
    answer_text = result['answer']
    citations = []
    for doc in result.get('context', []):
        metadata = doc.metadata #since it is Document() object it will give error when we use doc["metadata"]
        citation = f"{metadata.get('title', '?')}, page {metadata.get('page', '?')}, {metadata.get('source', '')}"
        citations.append(citation)
    print(f"[DEBUG] Formatted answer with {len(citations)} citations.")
    final_output = f"{answer_text}\n\nSources:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(citations))
    return final_output
