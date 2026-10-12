import pytest
from langchain_core.documents import Document

from agent import DocumentationAgent, NOT_FOUND


class FakeRunnable:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def invoke(self, value):
        self.calls.append(value)
        return self.result(value) if callable(self.result) else self.result


def make_documents():
    return [
        Document(page_content="Triton deployment", metadata={"repo": "triton"}),
        Document(page_content="TensorRT-LLM serving", metadata={"repo": "tensorrt-llm"}),
    ]


def test_search_docs_filters_by_repository():
    retriever = FakeRunnable(make_documents())
    agent = DocumentationAgent(retriever, FakeRunnable("answer"))

    documents = agent.search_docs("deployment", repo_filter="triton")

    assert [document.metadata["repo"] for document in documents] == ["triton"]
    assert retriever.calls == ["deployment"]


def test_ambiguous_question_returns_clarification_without_searching():
    retriever = FakeRunnable(make_documents())
    agent = DocumentationAgent(retriever, FakeRunnable("answer"))

    result = agent.run("How do I deploy?")

    assert result.needs_clarification is True
    assert result.trace == ["clarify"]
    assert "Triton Inference Server" in result.answer
    assert retriever.calls == []


def test_repository_filter_skips_clarification():
    retriever = FakeRunnable(make_documents())
    answer_chain = FakeRunnable("grounded answer")
    agent = DocumentationAgent(retriever, answer_chain)

    result = agent.run("How do I deploy?", repo_filter="triton")

    assert result.needs_clarification is False
    assert result.answer == "grounded answer"
    assert result.trace == ["search_docs", "answer"]


def test_empty_retrieval_returns_explicit_not_found():
    agent = DocumentationAgent(FakeRunnable([]), FakeRunnable("should not run"))

    result = agent.run("unknown question", repo_filter="triton")

    assert result.answer == NOT_FOUND
    assert result.documents == []
    assert result.trace == ["search_docs", "not_found"]


def test_answer_uses_retrieved_context():
    documents = [Document(page_content="Triton uses models.", metadata={"repo": "triton"})]
    answer_chain = FakeRunnable("grounded answer")
    agent = DocumentationAgent(FakeRunnable(documents), answer_chain)

    result = agent.run("How does Triton work?", repo_filter="triton")

    assert result.answer == "grounded answer"
    assert result.trace == ["search_docs", "answer"]
    assert answer_chain.calls == [
        {
            "input": "How does Triton work?",
            "context": "Triton uses models.",
        }
    ]


def test_code_topic_uses_code_chain_and_records_trace():
    documents = [Document(page_content="Use endpoint X.", metadata={"repo": "triton"})]
    code_chain = FakeRunnable("```python\nprint('X')\n```")
    agent = DocumentationAgent(
        FakeRunnable(documents),
        FakeRunnable("answer"),
        code_chain=code_chain,
    )

    result = agent.run("How does X work?", code_topic="Calling X")

    assert result.answer.startswith("```python")
    assert result.trace == ["search_docs", "generate_code_sample"]
    assert code_chain.calls[0]["context"] == "Use endpoint X."
    assert "Calling X" in code_chain.calls[0]["input"]


def test_max_steps_prevents_generation():
    answer_chain = FakeRunnable("should not run")
    agent = DocumentationAgent(
        FakeRunnable(make_documents()),
        answer_chain,
        max_steps=1,
    )

    result = agent.run("What is Triton?", repo_filter="triton")

    assert result.answer == NOT_FOUND
    assert result.trace == ["search_docs"]
    assert answer_chain.calls == []


def test_max_steps_must_be_positive():
    with pytest.raises(ValueError, match="max_steps must be positive"):
        DocumentationAgent(FakeRunnable([]), FakeRunnable("answer"), max_steps=0)
