"""Run retrieval-only evaluation and report hit rate, MRR, and latency."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core import create_retriever, load_chunk_artifact, load_or_create_vectorstore
from eval.questions import QUESTIONS


def source_matches(document_source: str, expected_source: str) -> bool:
    return document_source.replace("\\", "/").endswith(expected_source)


def evaluate(top_k: int, force_reindex: bool, mode: str) -> dict:
    vectorstore = load_or_create_vectorstore(force_reindex=force_reindex)
    chunks = load_chunk_artifact()
    retriever = create_retriever(vectorstore, chunks, mode, top_k)
    rows = []
    reciprocal_ranks = []

    for item in QUESTIONS:
        started = time.perf_counter()
        documents = retriever.invoke(item.question)
        latency_ms = (time.perf_counter() - started) * 1000
        matched_rank = next(
            (
                rank
                for rank, document in enumerate(documents, start=1)
                if source_matches(
                    f"{document.metadata.get('repo', '')}/"
                    f"{document.metadata.get('file_path', '')}",
                    item.expected_source,
                )
            ),
            None,
        )
        if matched_rank is not None:
            reciprocal_ranks.append(1 / matched_rank)
        rows.append(
            {
                "question": item.question,
                "expected_source": item.expected_source,
                "matched_rank": matched_rank,
                "hit": matched_rank is not None,
                "latency_ms": round(latency_ms, 2),
            }
        )

    return {
        "retriever": mode,
        "top_k": top_k,
        "question_count": len(QUESTIONS),
        "hit_rate": sum(row["hit"] for row in rows) / len(rows),
        "mrr": sum(reciprocal_ranks) / len(rows),
        "mean_latency_ms": sum(row["latency_ms"] for row in rows) / len(rows),
        "p95_latency_ms": sorted(row["latency_ms"] for row in rows)[
            max(0, int(len(rows) * 0.95) - 1)
        ],
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--mode",
        choices=("naive", "hybrid", "hybrid_rerank"),
        default="naive",
    )
    parser.add_argument("--force-reindex", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "eval" / "naive.json",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    report = evaluate(args.top_k, args.force_reindex, args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"hit@{args.top_k}: {report['hit_rate']:.3f} | "
        f"MRR: {report['mrr']:.3f} | "
        f"mean latency: {report['mean_latency_ms']:.1f} ms | "
        f"questions: {report['question_count']}"
    )


if __name__ == "__main__":
    main()
