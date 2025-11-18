from core import *

def main():
    docs = load_pdfs("../data/pdf")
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
