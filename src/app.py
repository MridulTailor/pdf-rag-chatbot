import streamlit as st
from core import *

st.title("PDF RAG Chatbot")

query = st.text_input("Ask a question:")

if st.button("Submit"):
    docs = load_pdfs("../data/pdf")
    chunks = chunk_documents(docs)
    embedding_model = create_embeddings()
    qdrant = create_vectorstore(chunks, embedding_model)
    doc_chain = create_llm_chain()
    retrieval_chain = create_retrieval_chain_func(qdrant, doc_chain)
    
    result = retrieval_chain.invoke({"input": query})
    final_output = format_answer_with_citations(result)
    st.text_area("Answer", final_output, height=400)
