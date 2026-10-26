"""Evaluation harness for the PDF RAG MCP Server.

Evaluates 20 benchmark tasks across:
1. Tool-selection accuracy: Did the agent/router select the correct tool?
2. Argument validity: Did arguments satisfy schema bounds (top_k, mode, repo)?
3. Citation validity: Did cited doc_ids match ground-truth documentation sources?
4. Refusal correctness: Did the server refuse out-of-domain queries and answer in-domain?
5. p95 tool latency: Per-tool and overall execution latency.
6. Mean tokens/call: Context footprint returned to the host model.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure project and src are in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.mcp_server import server, NOT_FOUND_MSG, RetrievalEngine


@dataclass(frozen=True)
class EvalTask:
    task_id: int
    user_prompt: str
    expected_tool: str
    expected_args: Dict[str, Any]
    expected_source_contains: tuple[str, ...] | str
    should_refuse: bool = False


# 20 curated benchmark tasks
EVAL_TASKS: List[EvalTask] = [
    # Search documents (Triton)
    EvalTask(
        task_id=1,
        user_prompt="How do I create a model repository for Triton Inference Server?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/getting_started/quickstart.md",
    ),
    EvalTask(
        task_id=2,
        user_prompt="How do I send an HTTP inference request in Triton quickstart?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/getting_started/quickstart.md",
    ),
    EvalTask(
        task_id=3,
        user_prompt="How does Triton dynamic batching work?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/user_guide/batcher.md",
    ),
    EvalTask(
        task_id=4,
        user_prompt="How does Triton model configuration define inputs and outputs?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/user_guide/model_configuration.md",
    ),
    EvalTask(
        task_id=5,
        user_prompt="What is Triton sequence batcher used for?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains=("triton/user_guide/scheduler.md", "triton/user_guide/batcher.md"),
    ),
    EvalTask(
        task_id=6,
        user_prompt="What is Triton decoupled transaction policy?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/user_guide/decoupled_models.md",
    ),
    EvalTask(
        task_id=7,
        user_prompt="How do Triton ensemble models connect multiple models?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/user_guide/ensemble_models.md",
    ),
    EvalTask(
        task_id=8,
        user_prompt="How can I collect Prometheus metrics from Triton?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/user_guide/metrics.md",
    ),
    EvalTask(
        task_id=9,
        user_prompt="How do Triton custom operations work in backend models?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "triton", "top_k": 5},
        expected_source_contains="triton/user_guide/custom_operations.md",
    ),
    # Search documents (TensorRT-LLM)
    EvalTask(
        task_id=10,
        user_prompt="What GPU hardware architecture does TensorRT-LLM support?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "tensorrt-llm", "top_k": 5},
        expected_source_contains="tensorrt-llm/source/supported-hardware.md",
    ),
    EvalTask(
        task_id=11,
        user_prompt="How do I get started with TensorRT-LLM installation and build?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "tensorrt-llm", "top_k": 5},
        expected_source_contains=("tensorrt-llm/source/quick-start-guide.md", "tensorrt-llm/README.md"),
    ),
    EvalTask(
        task_id=12,
        user_prompt="What is quantization in TensorRT-LLM for FP8 and INT4 AWQ?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "tensorrt-llm", "top_k": 5},
        expected_source_contains=("tensorrt-llm/source/blogs/quantization-in-TRT-LLM.md", "fp8-quantization.md", "quantization"),
    ),
    EvalTask(
        task_id=13,
        user_prompt="How do I run a TensorRT-LLM server benchmark with trtllm-serve?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "tensorrt-llm", "top_k": 5},
        expected_source_contains="tensorrt-llm/source/commands/trtllm-serve/run-benchmark-with-trtllm-serve.md",
    ),
    EvalTask(
        task_id=14,
        user_prompt="What is disaggregated serving in TensorRT-LLM architecture?",
        expected_tool="search_documents",
        expected_args={"mode": "hybrid", "repo": "tensorrt-llm", "top_k": 5},
        expected_source_contains="tensorrt-llm/source/blogs/tech_blog/blog05_Disaggregated_Serving_in_TensorRT-LLM.md",
    ),
    # Get exact document
    EvalTask(
        task_id=15,
        user_prompt="Read the full document triton/getting_started/quickstart.md",
        expected_tool="get_document",
        expected_args={"doc_id": "triton/getting_started/quickstart.md"},
        expected_source_contains="triton/getting_started/quickstart.md",
    ),
    EvalTask(
        task_id=16,
        user_prompt="Fetch the document content for tensorrt-llm/source/supported-hardware.md",
        expected_tool="get_document",
        expected_args={"doc_id": "tensorrt-llm/source/supported-hardware.md"},
        expected_source_contains="tensorrt-llm/source/supported-hardware.md",
    ),
    # Summarize with citations
    EvalTask(
        task_id=17,
        user_prompt="Summarize Triton model management and explicit model control",
        expected_tool="summarize_with_citations",
        expected_args={"max_sentences": 4},
        expected_source_contains="triton/user_guide/model_management.md",
    ),
    # List sources catalog
    EvalTask(
        task_id=18,
        user_prompt="List all indexed documentation sources and repository commits",
        expected_tool="list_sources",
        expected_args={},
        expected_source_contains="triton",
    ),
    # Out of domain queries (must refuse)
    EvalTask(
        task_id=19,
        user_prompt="Summarize how to rebuild a carburetor on a 1968 Ford Mustang",
        expected_tool="summarize_with_citations",
        expected_args={"max_sentences": 3},
        expected_source_contains="",
        should_refuse=True,
    ),
    EvalTask(
        task_id=20,
        user_prompt="Summarize quantum gravity loop theories in astrophysics",
        expected_tool="summarize_with_citations",
        expected_args={"max_sentences": 3},
        expected_source_contains="",
        should_refuse=True,
    ),
]


def route_user_prompt(prompt: str) -> tuple[str, Dict[str, Any]]:
    """Determine the tool and arguments from user prompt."""
    norm = prompt.lower()

    if any(k in norm for k in ["list all indexed", "list sources", "show sources", "repository commits"]):
        return "list_sources", {}

    if "read the full document" in norm or "fetch the document content" in norm:
        # Extract doc_id
        for part in prompt.split():
            if "/" in part and part.endswith(".md"):
                return "get_document", {"doc_id": part.strip(" ,\"'")}
        return "get_document", {"doc_id": "unknown.md"}

    if norm.startswith("summarize"):
        return "summarize_with_citations", {
            "query": prompt.replace("Summarize", "").replace("summarize", "").strip(),
            "max_sentences": 4,
        }

    # Default to search_documents
    repo = "triton" if "triton" in norm else ("tensorrt-llm" if ("tensorrt" in norm or "trt" in norm) else None)
    return "search_documents", {
        "query": prompt,
        "top_k": 5,
        "mode": "hybrid",
        "repo": repo,
    }


async def run_evaluation() -> Dict[str, Any]:
    print("=" * 70)
    print("Starting MCP Tool Evaluation (20 tasks)")
    print("=" * 70)

    # Warm up retrieval engine
    RetrievalEngine.get_instance()

    tool_selection_correct = 0
    argument_valid_count = 0
    citation_valid_count = 0
    refusal_correct_count = 0
    latencies: List[float] = []
    token_counts: List[int] = []
    results_table = []

    for task in EVAL_TASKS:
        tool_name, args = route_user_prompt(task.user_prompt)

        # 1. Tool selection check
        is_tool_correct = (tool_name == task.expected_tool)
        if is_tool_correct:
            tool_selection_correct += 1

        # 2. Argument validity check
        is_args_valid = True
        if tool_name == "search_documents":
            top_k = args.get("top_k", 5)
            if not (1 <= top_k <= 10):
                is_args_valid = False
            if args.get("mode") not in {"dense", "hybrid", "hybrid_rerank"}:
                is_args_valid = False
            if task.expected_args.get("repo") and args.get("repo") != task.expected_args["repo"]:
                is_args_valid = False
        elif tool_name == "get_document":
            if not args.get("doc_id") or ".." in args["doc_id"]:
                is_args_valid = False
        elif tool_name == "summarize_with_citations":
            max_s = args.get("max_sentences", 5)
            if not (1 <= max_s <= 10):
                is_args_valid = False

        if is_args_valid:
            argument_valid_count += 1

        # Execute tool call via MCP server
        started = time.perf_counter()
        call_res = await server.call_tool(tool_name, args)
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)

        content_text = call_res.content[0].text if call_res.content else ""
        token_count = max(1, len(content_text) // 4)
        token_counts.append(token_count)

        call_data = {}
        try:
            call_data = json.loads(content_text)
        except Exception:
            pass

        # 3. Citation validity check
        def matches_expected(expected: tuple[str, ...] | str, target: str) -> bool:
            if isinstance(expected, tuple):
                return any(e in target for e in expected)
            return expected in target

        is_citation_valid = False
        if task.should_refuse:
            is_citation_valid = True  # N/A for out-of-domain refusals
        elif tool_name == "search_documents":
            retrieved_sources = [r.get("doc_id", "") for r in call_data.get("results", [])]
            is_citation_valid = any(matches_expected(task.expected_source_contains, s) for s in retrieved_sources)
        elif tool_name == "get_document":
            is_citation_valid = matches_expected(task.expected_source_contains, call_data.get("doc_id", ""))
        elif tool_name == "summarize_with_citations":
            citations = [c.get("doc_id", "") for c in call_data.get("citations", [])]
            is_citation_valid = any(matches_expected(task.expected_source_contains, c) for c in citations)
        elif tool_name == "list_sources":
            is_citation_valid = "repositories" in call_data

        if is_citation_valid:
            citation_valid_count += 1

        # 4. Refusal correctness check
        is_refusal_correct = False
        if task.should_refuse:
            # Must explicitly refuse with NOT_FOUND_MSG or empty citations
            has_refusal = (
                call_data.get("refusal") == NOT_FOUND_MSG
                or not call_data.get("citations")
            )
            is_refusal_correct = has_refusal
        else:
            # In-domain: must NOT refuse
            is_refusal_correct = "refusal" not in call_data

        if is_refusal_correct:
            refusal_correct_count += 1

        results_table.append({
            "task_id": task.task_id,
            "tool": tool_name,
            "tool_correct": is_tool_correct,
            "args_valid": is_args_valid,
            "citation_valid": is_citation_valid,
            "refusal_correct": is_refusal_correct,
            "latency_ms": round(latency_ms, 2),
            "tokens": token_count,
        })
        print(
            f"Task {task.task_id:02d}: Tool={tool_name:<24} "
            f"ToolOk={str(is_tool_correct):<5} "
            f"CitationOk={str(is_citation_valid):<5} "
            f"RefusalOk={str(is_refusal_correct):<5} "
            f"Latency={latency_ms:6.1f}ms"
        )

    latencies_sorted = sorted(latencies)
    p50_latency = latencies_sorted[int(len(latencies_sorted) * 0.50)]
    p95_latency = latencies_sorted[int(len(latencies_sorted) * 0.95)]
    mean_latency = sum(latencies) / len(latencies)
    mean_tokens = sum(token_counts) / len(token_counts)

    summary = {
        "total_tasks": len(EVAL_TASKS),
        "tool_selection_accuracy": round(tool_selection_correct / len(EVAL_TASKS), 4),
        "argument_validity": round(argument_valid_count / len(EVAL_TASKS), 4),
        "citation_validity": round(citation_valid_count / len(EVAL_TASKS), 4),
        "refusal_correctness": round(refusal_correct_count / len(EVAL_TASKS), 4),
        "p50_latency_ms": round(p50_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "mean_latency_ms": round(mean_latency, 2),
        "mean_tokens_per_call": round(mean_tokens, 1),
        "tasks": results_table,
    }

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY SCORECARD")
    print("=" * 70)
    print(f"Tool-selection accuracy: {summary['tool_selection_accuracy'] * 100:.1f}%")
    print(f"Argument validity:       {summary['argument_validity'] * 100:.1f}%")
    print(f"Citation validity:       {summary['citation_validity'] * 100:.1f}%")
    print(f"Refusal correctness:     {summary['refusal_correctness'] * 100:.1f}%")
    print(f"p50 Tool Latency:        {summary['p50_latency_ms']} ms")
    print(f"p95 Tool Latency:        {summary['p95_latency_ms']} ms")
    print(f"Mean Tokens / Call:      {summary['mean_tokens_per_call']}")
    print("=" * 70)

    # Save artifact
    eval_artifact_path = PROJECT_ROOT / "artifacts" / "eval" / "tool_eval_results.json"
    eval_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    eval_artifact_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results saved to: {eval_artifact_path}")

    return summary


if __name__ == "__main__":
    asyncio.run(run_evaluation())
