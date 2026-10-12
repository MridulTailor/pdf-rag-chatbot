from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api
from agent import AgentResult


class FakeAgent:
    def run(self, question, repo_filter=None, code_topic=None):
        return AgentResult(
            answer="Triton answer",
            documents=[
                Document(
                    page_content="Triton content",
                    metadata={
                        "source": "/tmp/triton.md",
                        "heading_path": "Overview",
                        "github_url": "https://example.com/triton.md",
                    },
                )
            ],
            trace=["search_docs", "answer"],
        )


def test_health_reports_api_readiness(monkeypatch):
    monkeypatch.setattr(api, "_agent", None)
    client = TestClient(api.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "ready": False}


def test_ask_returns_answer_sources_and_trace(monkeypatch):
    monkeypatch.setattr(api, "_build_agent", lambda: FakeAgent())
    client = TestClient(api.app)

    response = client.post("/ask", json={"question": "What is Triton?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Triton answer"
    assert body["sources"] == [
        "[triton.md — Overview](https://example.com/triton.md)"
    ]
    assert body["trace"] == ["search_docs", "answer"]
    assert body["latency_ms"] >= 0


def test_ask_rejects_blank_questions():
    client = TestClient(api.app)

    response = client.post("/ask", json={"question": " "})

    assert response.status_code == 422
