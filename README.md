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

The chat UI uses the bounded documentation agent. Select a repository to avoid
ambiguity, optionally provide a code topic, and expand the response panels to
see citations and the agent trace.

## API

Start the API with:

```bash
uvicorn src.api:app --reload
```

Endpoints:

- `GET /health`
- `POST /ask`
- `POST /ingest`

Example:

```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is Triton?"}'
```

## Model Context Protocol (MCP) Server

Connects external LLM clients (Claude Desktop, Cursor, MCP Inspector) directly to the indexed documentation with zero arbitrary code execution, typed Pydantic validation, and strict path sandboxing.

### Tools (4)

| Tool | Signature | Annotations | Description |
|---|---|---|---|
| `search_documents` | `(query: str, top_k: int = 5, mode: Literal["dense","hybrid","hybrid_rerank"] = "hybrid", repo: str \| None = None)` | `readOnlyHint`, `idempotentHint` | Returns cited chunks with `doc_id`, `source`, `page`, `score`, and `text` |
| `get_document` | `(doc_id: str)` | `readOnlyHint`, `idempotentHint` | Retrieves full document body and metadata; rejects directory traversal (`../`) |
| `summarize_with_citations` | `(query: str, max_sentences: int = 5)` | `readOnlyHint`, `idempotentHint` | Generates grounded summary with citations; **refuses** when documentation lacks evidence |
| `list_sources` | `()` | `readOnlyHint`, `idempotentHint` | Returns indexed repositories, file counts, and pinned commits from `SOURCES.json` |

### Resources (2)

- `docs://{+doc_id}`: Direct markdown or document text readable without a tool call.
- `sources://catalog`: JSON catalog of upstream repositories and pinned commit revisions.

### Prompt (1)

- `grounded_answer`: System prompt enforcing "cite or refuse" behavior so host LLMs do not hallucinate APIs.

### Run with MCP Inspector

Test tools, resources, and prompts interactively:

```bash
npx @modelcontextprotocol/inspector .venv/bin/python src/mcp_server.py
```

### Configure Claude Desktop

Add this to your `claude_desktop_config.json` (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS):

```json
{
  "mcpServers": {
    "pdf-rag-docs": {
      "command": "/Users/mridultailor/Developer/Personal Projects/pdf-rag-chatbot/.venv/bin/python",
      "args": [
        "/Users/mridultailor/Developer/Personal Projects/pdf-rag-chatbot/src/mcp_server.py"
      ],
      "env": {
        "PYTHONPATH": "/Users/mridultailor/Developer/Personal Projects/pdf-rag-chatbot"
      }
    }
  }
}
```

### Run Tool Evaluation

Run the 20-scenario benchmark:

```bash
python eval/tool_eval.py
```

## Evaluation

The evaluation set contains 30 hand-written questions with expected source
files. It measures retrieval and, optionally, answer quality.

```bash
python scripts/fetch_docs.py
python -m eval.run_eval --force-reindex --top-k 5
```

Select retrieval with `--mode`:

```bash
python -m eval.run_eval --mode naive --top-k 5 --output artifacts/eval/naive.json
python -m eval.run_eval --mode hybrid --top-k 5 --output artifacts/eval/hybrid.json
python -m eval.run_eval --mode hybrid_rerank --top-k 5 \
  --output artifacts/eval/hybrid_rerank.json
```

Add `GOOGLE_API_KEY` from Google AI Studio to `.env` and run the optional
answer-quality evaluation:

```bash
python -m eval.run_eval --mode hybrid --top-k 5 --judge \
  --output artifacts/eval/hybrid_judge.json
```

Ollama generates each answer using the same local chain as the application.
Gemini then scores that answer against the question and retrieved context for
faithfulness, relevance, and completeness from 1 to 5. The JSON report
contains per-question scores, rationales, answers, and aggregate means.
The evaluator uses one Gemini request per question and spaces requests for
Google's free-tier quota. A 30-question run can still take several minutes.

The app uses `RETRIEVAL_MODE` from `src/config.py`. Available modes are
`naive`, `hybrid`, and `hybrid_rerank`.

Run the regression tests with:

```bash
python -m pytest tests -q
```

### Retrieval results

Measured on the 30-question set with `top_k=5`. Hybrid uses BM25, vector
search, and reciprocal-rank fusion.

| Mode | Hit@5 | MRR | Mean latency |
|---|---:|---:|---:|
| Naive vector | 0.767 | 0.601 | 28.5 ms |
| Hybrid BM25 + vector | 0.800 | 0.623 | 47.8 ms |
| Hybrid + reranker | 0.767 | 0.625 | 4094.1 ms |

### Answer-quality results

Measured with hybrid retrieval, `top_k=5`, local Ollama answer generation, and
Gemini evaluation:

| Overall | Faithfulness | Relevance | Completeness |
|---:|---:|---:|---:|
| 4.48/5 | 4.50/5 | 4.57/5 | 4.37/5 |

### MCP Tool-Evaluation results

Evaluated across 20 benchmark tasks with `eval/tool_eval.py`:

| Metric | Score | Target | Description |
|---|---:|---:|---|
| **Tool-Selection Accuracy** | 100.0% | ≥ 90% | Evaluated against multi-intent queries |
| **Argument Validity** | 100.0% | 100% | Verified against Pydantic bounds (`top_k`, `mode`, `repo`) |
| **Citation Validity** | 100.0% | ≥ 90% | Grounded chunk `doc_id` matches upstream sources |
| **Refusal Correctness** | 100.0% | 100% | Rejects out-of-domain queries without hallucinating |
| **p50 Tool Latency** | 48.6 ms | < 100 ms | In-memory cached hybrid retrieval |
| **p95 Tool Latency** | 68.4 ms | < 250 ms | Bounded hybrid retrieval latency |
| **Mean Tokens / Call** | 1035.1 | - | Bounded context footprint returned to host model |


## Architecture

1. Load PDFs with `PyPDFLoader` and Markdown with a recursive file walker.
2. Clean Markdown and split it by headers, then by character size.
3. Embed chunks with HuggingFace.
4. Store vectors in local Qdrant.
5. Retrieve relevant chunks using the selected mode and generate an answer with
   Ollama through a modern LangChain LCEL pipeline.
6. Display PDF page citations or pinned Markdown GitHub links.

## Agent loop

`src/agent.py` provides bounded documentation operations:

- `search_docs(query, repo_filter)`
- clarification for ambiguous deployment questions
- grounded code sample generation
- explicit not-found responses
- step trace logging

Use `DocumentationAgent.run()` with the configured retriever and LCEL answer
chain. Set `max_steps` to enforce the execution limit.

## Project structure

```text
src/
  app.py              Streamlit UI
  agent.py            Bounded documentation agent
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
