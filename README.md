# PDF RAG Chatbot

RAG chatbot for uploaded PDFs and Markdown documentation. It uses local
HuggingFace embeddings, Qdrant, Ollama, and Streamlit.

## Requirements

- Python 3.13+
- Ollama
- Git

## Setup

```bash
git clone <repository-url>
cd pdf-rag-chatbot

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

ollama pull llama3
```

On Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Fetch documentation

Fetches Triton and TensorRT-LLM Markdown documentation into the ignored
`data/docs/` directory and records source commits in
`data/docs/SOURCES.json`.

```bash
python scripts/fetch_docs.py
```

## Run the app

```bash
streamlit run src/app.py
```

Upload PDFs in the sidebar, or run the documentation fetcher before starting
the app. Click **Refresh** after adding documents.

## Evaluation

The evaluation set contains 30 hand-written questions with expected source
files. It measures retrieval without an LLM judge.

```bash
python scripts/fetch_docs.py
python eval/run_eval.py --force-reindex --top-k 5
```

Results are saved to `artifacts/eval/naive.json`.

### Naive vector baseline

Measured with `BAAI/bge-small-en-v1.5`, local Qdrant, and `top_k=5`.

| Metric | Result |
|---|---:|
| Questions | 30 |
| Hit@5 | 0.767 |
| MRR | 0.601 |
| Mean latency | 31.8 ms |
| P95 latency | 33.95 ms |

## Architecture

1. Load PDFs with `PyPDFLoader` and Markdown with a recursive file walker.
2. Clean Markdown and split it by headers, then by character size.
3. Embed chunks with HuggingFace.
4. Store vectors in local Qdrant.
5. Retrieve relevant chunks and generate an answer with Ollama through a
   modern LangChain LCEL pipeline.
6. Display PDF page citations or pinned Markdown GitHub links.

## Project structure

```text
src/
  app.py              Streamlit UI
  config.py           Configuration
  core.py             Loading, chunking, indexing, retrieval, generation
  pipeline.py         CLI pipeline
  utils.py            Utilities
scripts/
  fetch_docs.py       Documentation fetcher
eval/
  questions.py        Evaluation questions
  run_eval.py         Retrieval evaluation
data/
  pdf/                PDF documents
  docs/               Ignored fetched documentation
artifacts/
  vectorstore/       Ignored Qdrant storage
  chunks.json        Ignored chunk metadata
requirements.txt      Python dependencies
```

## Configuration

Edit [src/config.py](src/config.py) to change:

- Embedding model and device
- Ollama model
- Chunk size and overlap
- Retriever result count
- Local storage paths
