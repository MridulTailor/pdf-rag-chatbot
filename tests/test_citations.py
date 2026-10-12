from langchain_core.documents import Document

from core import format_answer_with_citations


def test_markdown_citations_include_heading_and_link():
    document = Document(
        page_content="Triton deployment",
        metadata={
            "source": "/tmp/deploy.md",
            "heading_path": "Deployment / Kubernetes",
            "github_url": "https://github.com/example/deploy.md",
        },
    )

    result = format_answer_with_citations(
        {"answer": "Use Kubernetes.", "context": [document, document]}
    )

    assert result["answer_text"] == "Use Kubernetes."
    assert result["sources_text"] == [
        "[deploy.md — Deployment / Kubernetes](https://github.com/example/deploy.md)"
    ]


def test_pdf_citations_include_page_and_deduplicate():
    document = Document(
        page_content="PDF content",
        metadata={"source": "/tmp/guide.pdf", "page": 2},
    )

    result = format_answer_with_citations(
        {"answer": "See the guide.", "context": [document, document]}
    )

    assert result["sources_text"] == ["guide.pdf, page 2"]
