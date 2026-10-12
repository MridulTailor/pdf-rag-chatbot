import streamlit as st
from pathlib import Path
from datetime import datetime
import json
import time

from core import (
    load_or_create_vectorstore,
    get_pdf_files,
    get_markdown_files,
    save_uploaded_files,
    create_llm_chain,
    create_chat_model,
    create_retriever,
    create_retrieval_chain_func,
    format_answer_with_citations,
    load_chunk_artifact,
)
from agent import DocumentationAgent, create_code_chain
from config import (
    PDF_FOLDER,
    VECTORSTORE_PATH,
    APP_TITLE,
    MAX_CHAT_HISTORY,
    MAX_FILE_SIZE_MB,
    RETRIEVAL_MODE,
    RETRIEVER_K,
)

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="robot",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .citation {
        background-color: #e8f4f8;
        padding: 0.5rem;
        border-left: 3px solid #1f77b4;
        margin: 0.5rem 0;
        border-radius: 0.25rem;
    }
    .stButton button {
        width: 100%;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize all session state variables in one place"""
    defaults = {
        "vectorstore": None,
        "indexed_files": [],
        "chat_history": [],
        "retrieval_chain": None,
        "documentation_agent": None,
        "last_uploaded": [],
        "total_questions": 0,
        "index_loaded": False,
    }
    
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


initialize_session_state()

def create_chains():
    """Create LLM and retrieval chains - centralized function to avoid duplication"""
    if st.session_state.vectorstore and not st.session_state.retrieval_chain:
        llm = create_chat_model()
        doc_chain = create_llm_chain(llm=llm)
        chunks = load_chunk_artifact()
        retriever = create_retriever(
            st.session_state.vectorstore,
            chunks,
            mode=RETRIEVAL_MODE,
            retriever_k=RETRIEVER_K,
        )
        st.session_state.retrieval_chain = create_retrieval_chain_func(
            st.session_state.vectorstore,
            doc_chain,
            chunks=chunks,
        )
        st.session_state.documentation_agent = DocumentationAgent(
            retriever=retriever,
            answer_chain=doc_chain,
            code_chain=create_code_chain(llm),
        )
        st.session_state.index_loaded = True

def load_index(force_reindex=False):
    """Load or create vector store index"""
    try:
        with st.spinner(("Re-indexing" if force_reindex else "Loading") + " documents..."):
            st.session_state.vectorstore = load_or_create_vectorstore(
                folder_path=PDF_FOLDER,
                vectorstore_path=VECTORSTORE_PATH,
                force_reindex=force_reindex
            )
            st.session_state.indexed_files = get_pdf_files(PDF_FOLDER)
            create_chains()
            return True
    except Exception as e:
        st.error(f"Indexing failed: {str(e)}")
        return False

def validate_file_size(uploaded_files):
    """Validate uploaded file sizes"""
    max_size_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    oversized_files = []
    
    for file in uploaded_files:
        if file.size > max_size_bytes:
            oversized_files.append((file.name, file.size / (1024 * 1024)))
    
    return oversized_files

def export_chat_history():
    """Export chat history as JSON"""
    if not st.session_state.chat_history:
        return None
    
    export_data = {
        "export_date": datetime.now().isoformat(),
        "total_messages": len(st.session_state.chat_history),
        "messages": st.session_state.chat_history
    }
    
    return json.dumps(export_data, indent=2)

def get_file_size_str(path: Path) -> str:
    """Get human-readable file size"""
    size_bytes = path.stat().st_size
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"

if not st.session_state.index_loaded:
    collection_path = VECTORSTORE_PATH / "collection" / "docs"
    if collection_path.exists():
        load_index(force_reindex=False)

with st.sidebar:
    st.title(APP_TITLE)
    st.caption("Ask questions about your documents using AI")
    
    st.divider()
    
    with st.expander("Upload PDFs", expanded=False):
        st.caption(f"Maximum file size: {MAX_FILE_SIZE_MB}MB per file")
        
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True,
            label_visibility="collapsed",
            help=f"Upload one or more PDF files (max {MAX_FILE_SIZE_MB}MB each)"
        )
        
        if uploaded_files:
            oversized = validate_file_size(uploaded_files)
            
            if oversized:
                st.error("The following files exceed the size limit:")
                for name, size in oversized:
                    st.write(f"  - {name} ({size:.1f}MB)")
            else:
                new_files = [f.name for f in uploaded_files]
                if new_files != st.session_state.last_uploaded:
                    st.session_state.last_uploaded = new_files
                    
                    count = save_uploaded_files(uploaded_files, PDF_FOLDER)
                    st.success(f"Uploaded {count} file(s)")
                    
                    if load_index(force_reindex=True):
                        st.success("Documents indexed successfully!")
                        st.rerun()

    pdf_files = get_pdf_files(PDF_FOLDER)
    markdown_files = get_markdown_files()
    
    with st.expander(
        f"Documents ({len(pdf_files) + len(markdown_files)})", expanded=True
    ):
        if pdf_files or markdown_files:
            for pdf in sorted(pdf_files):
                pdf_path = PDF_FOLDER / pdf
                size_str = get_file_size_str(pdf_path)
                st.text(f"{pdf}\n   {size_str}")
            for markdown in sorted(markdown_files):
                st.text(f"{markdown}\n   Markdown documentation")
        else:
            st.info("No documents uploaded yet")
    
    st.divider()
    st.subheader("Index Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Refresh", use_container_width=True, help="Re-index all documents"):
            if not pdf_files and not markdown_files:
                st.warning("No documents to index")
            else:
                if load_index(force_reindex=True):
                    st.success("Index refreshed!")
                    st.rerun()
    
    with col2:
        if st.button("Clear", use_container_width=True, help="Clear the index from memory"):
            st.session_state.vectorstore = None
            st.session_state.indexed_files = []
            st.session_state.retrieval_chain = None
            st.session_state.documentation_agent = None
            st.session_state.index_loaded = False
            st.success("Index cleared")
            st.rerun()
    
    if st.session_state.vectorstore:
        st.success(f"{len(st.session_state.indexed_files)} document(s) indexed")
    else:
        st.warning("No index loaded")
    
    st.divider()
    with st.expander("Statistics", expanded=False):
        st.metric("Total Documents", len(pdf_files) + len(markdown_files))
        st.metric("Questions Asked", st.session_state.total_questions)
        st.metric("Chat Messages", len(st.session_state.chat_history))
    
    st.divider()

    st.subheader("Chat Management")

    st.subheader("Query settings")
    repo_options = ["All documentation", "triton", "tensorrt-llm"]
    selected_repo = st.selectbox("Repository", repo_options)
    code_topic = st.text_input(
        "Code topic (optional)",
        placeholder="Generate a sample for a specific topic",
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Clear Chat", use_container_width=True, help="Clear chat history"):
            st.session_state.chat_history = []
            st.session_state.total_questions = 0
            st.success("Chat cleared")
            st.rerun()
    
    with col2:
        chat_export = export_chat_history()
        if chat_export:
            st.download_button(
                label="Export",
                data=chat_export,
                file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True,
                help="Download chat history as JSON"
            )
        else:
            st.button("Export", disabled=True, use_container_width=True,
                     help="No chat history to export")

st.title("Chat with Your Documents")
if not st.session_state.vectorstore:
    st.info("Please add documents and refresh the index to start chatting")
    st.stop()
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
if prompt := st.chat_input("Ask a question about your documents...", 
                           disabled=not st.session_state.vectorstore):
    
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    st.session_state.total_questions += 1
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                start_time = time.perf_counter()
                agent_result = st.session_state.documentation_agent.run(
                    prompt,
                    repo_filter=None if selected_repo == "All documentation" else selected_repo,
                    code_topic=code_topic or None,
                )
                total_time = time.perf_counter() - start_time
                final_output = format_answer_with_citations(
                    {"answer": agent_result.answer, "context": agent_result.documents}
                )
                if isinstance(final_output, dict):
                    answer_text = final_output["answer_text"]
                    sources = final_output["sources_text"]
                else:
                    answer_text = final_output
                    sources = []
                st.markdown(answer_text)
                with st.expander("Sources", expanded=False):
                    if sources:
                        for citation in sources:
                            st.markdown(citation)
                    else:
                        st.caption("No source documents were retrieved.")
                with st.expander("Agent trace", expanded=False):
                    for step in agent_result.trace:
                        st.write(step)
                with st.expander("Performance Metrics", expanded=False):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Total", f"{total_time:.2f}s")
                    with col2:
                        st.metric("Docs", len(agent_result.documents))
            
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer_text
                })
                
                if len(st.session_state.chat_history) > MAX_CHAT_HISTORY:
                    st.session_state.chat_history = \
                        st.session_state.chat_history[-MAX_CHAT_HISTORY:]
            
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_msg
                })