from pathlib import Path

from core import (
    chunk_documents,
    create_embeddings,
    create_llm_chain,
    create_retrieval_chain_func,
    create_vectorstore,
    format_answer_with_citations,
    load_documents,
)

def main():
    docs = load_documents(
        pdf_folder=Path("../data/pdf"),
        docs_folder=Path("../data/docs"),
    )
    chunks = chunk_documents(docs)
    embedding_model = create_embeddings()
    qdrant = create_vectorstore(chunks, embedding_model)
    doc_chain = create_llm_chain()
    retrieval_chain = create_retrieval_chain_func(qdrant, doc_chain)
    
    query = "test query here"
    result = retrieval_chain.invoke({"input": query})
    
    final_output = format_answer_with_citations(result)
    print(final_output)

if __name__ == "__main__":
    main()
