"""Run retrieval evaluation and optionally score answer quality with Gemini."""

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
from eval.judge import AnswerQualityJudge


def source_matches(document_source: str, expected_source: str) -> bool:
    return document_source.replace("\\", "/").endswith(expected_source)


def evaluate(
    top_k: int,
    force_reindex: bool,
    mode: str,
    judge: AnswerQualityJudge | None = None,
) -> dict:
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
        row = {
            "question": item.question,
            "expected_source": item.expected_source,
            "matched_rank": matched_rank,
            "hit": matched_rank is not None,
            "latency_ms": round(latency_ms, 2),
        }
        if judge:
            answer, score = judge.evaluate(item.question, documents)
            row["answer"] = answer
            row["quality"] = {
                "faithfulness": score.faithfulness,
                "relevance": score.relevance,
                "completeness": score.completeness,
                "overall": round(score.overall, 2),
                "rationale": score.rationale,
            }
        rows.append(row)

    report = {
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
    if judge:
        quality = [row["quality"] for row in rows]
        report["quality"] = {
            "scale": "1-5",
            "mean_faithfulness": sum(item["faithfulness"] for item in quality) / len(quality),
            "mean_relevance": sum(item["relevance"] for item in quality) / len(quality),
            "mean_completeness": sum(item["completeness"] for item in quality) / len(quality),
            "mean_overall": sum(item["overall"] for item in quality) / len(quality),
        }
    return report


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
        "--judge",
        action="store_true",
        help="Generate answers and score quality with Gemini using GOOGLE_API_KEY.",
    )
    parser.add_argument(
        "--judge-model",
        default="models/gemini-3.5-flash-lite",
        help="Gemini model used for answer generation and judging.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "eval" / "naive.json",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    judge = AnswerQualityJudge(args.judge_model) if args.judge else None
    report = evaluate(args.top_k, args.force_reindex, args.mode, judge=judge)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"hit@{args.top_k}: {report['hit_rate']:.3f} | "
        f"MRR: {report['mrr']:.3f} | "
        f"mean latency: {report['mean_latency_ms']:.1f} ms | "
        f"questions: {report['question_count']}"
    )
    if "quality" in report:
        print(
            f"LLM judge overall: {report['quality']['mean_overall']:.2f}/5 | "
            f"faithfulness: {report['quality']['mean_faithfulness']:.2f} | "
            f"relevance: {report['quality']['mean_relevance']:.2f} | "
            f"completeness: {report['quality']['mean_completeness']:.2f}"
        )


if __name__ == "__main__":
    main()
