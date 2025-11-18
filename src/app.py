import streamlit as st
from core import *

PDF_FOLDER = "../data/pdf"

st.title("PDF RAG Chatbot")

with st.sidebar:
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if uploaded_files:
        for uploaded_file in uploaded_files:
            save_path = os.path.join(PDF_FOLDER, uploaded_file.name)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        st.success(f"Uploaded {len(uploaded_files)} file(s).")

    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    selected_files = []
    st.subheader("Select PDFs to chat with:")
    for pdf in pdf_files:
        if st.checkbox(pdf, key=pdf):
            selected_files.append(pdf)

query = st.text_input("Ask a question:")

if st.button("Submit") and selected_files:
    docs = load_pdfs("../data/pdf")
    chunks = chunk_documents(docs)
    embedding_model = create_embeddings()
    qdrant = create_vectorstore(chunks, embedding_model)
    doc_chain = create_llm_chain()
    retrieval_chain = create_retrieval_chain_func(qdrant, doc_chain)
    
    result = retrieval_chain.invoke({"input": query})
    final_output = format_answer_with_citations(result)
    st.text_area("Answer", final_output, height=400)
else:
    st.warning("Please select at least one PDF to chat with.")