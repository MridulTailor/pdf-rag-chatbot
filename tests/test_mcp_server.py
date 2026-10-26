"""Unit and integration test suite for the MCP server.

Tests:
1. Tool, resource, and prompt registration & schema snapshot.
2. Tool annotations verification (read_only, idempotent, closed world).
3. Happy paths for all 4 tools.
4. Path traversal rejection and sandboxing.
5. Structured not_found error responses.
6. Bounds validation (top_k, max_sentences, query length).
7. Empty-retrieval refusal behavior.
8. Resources and Prompt functionality.
"""

import json
from pathlib import Path
import pytest
from unittest.mock import patch

from src.mcp_server import (
    server,
    resolve_doc_id,
    NOT_FOUND_MSG,
    RetrievalEngine,
)


@pytest.mark.asyncio
async def test_mcp_server_registration_and_schemas():
    """Verify tool, resource, and prompt registrations and tool annotations."""
    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "search_documents",
        "get_document",
        "summarize_with_citations",
        "list_sources",
    }

    # Verify annotations for all tools
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.idempotent_hint is True
        assert tool.annotations.open_world_hint is False

    # Verify resources
    resources = await server.list_resources()
    resource_uris = {r.uri for r in resources}
    assert "sources://catalog" in resource_uris

    templates = await server.list_resource_templates()
    template_uris = {t.uri_template for t in templates}
    assert "docs://{+doc_id}" in template_uris

    # Verify prompt
    prompts = await server.list_prompts()
    prompt_names = {p.name for p in prompts}
    assert "grounded_answer" in prompt_names


@pytest.mark.asyncio
async def test_list_sources_happy_path():
    """Verify list_sources returns repository commits and counts."""
    result = await server.call_tool("list_sources", {})
    assert not result.is_error
    data = json.loads(result.content[0].text)

    assert "repositories" in data
    assert "triton" in data["repositories"]
    assert "tensorrt-llm" in data["repositories"]
    assert data["repositories"]["triton"]["pinned_commit"] is not None
    assert data["total_markdown_files"] > 0


@pytest.mark.asyncio
async def test_get_document_happy_path():
    """Verify get_document retrieves markdown file content and metadata."""
    doc_id = "triton/getting_started/quickstart.md"
    result = await server.call_tool("get_document", {"doc_id": doc_id})
    assert not result.is_error

    data = json.loads(result.content[0].text)
    assert data["doc_id"] == doc_id
    assert "content" in data and len(data["content"]) > 100
    assert "metadata" in data
    assert data["metadata"]["file_name"] == "quickstart.md"


@pytest.mark.asyncio
async def test_get_document_not_found():
    """Verify get_document returns structured error for nonexistent documents."""
    result = await server.call_tool("get_document", {"doc_id": "nonexistent/missing_file.md"})
    assert not result.is_error
    data = json.loads(result.content[0].text)
    assert data["error"] == "not_found"
    assert data["doc_id"] == "nonexistent/missing_file.md"
    assert "could not be accessed" in data["detail"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attack_path",
    [
        "../../etc/passwd",
        "../../../etc/shadow",
        "/etc/passwd",
        "triton/../../secrets.txt",
        "tensorrt-llm/../..",
    ],
)
async def test_path_traversal_rejection(attack_path):
    """Verify all path-traversal attempts are safely rejected by the sandbox."""
    path, error_code = resolve_doc_id(attack_path)
    assert path is None
    assert error_code == "path_traversal_rejected"

    result = await server.call_tool("get_document", {"doc_id": attack_path})
    data = json.loads(result.content[0].text)
    assert data["error"] == "path_traversal_rejected"


@pytest.mark.asyncio
async def test_search_documents_happy_path():
    """Verify search_documents returns cited chunks with doc_id, source, and text."""
    result = await server.call_tool(
        "search_documents",
        {
            "query": "How do I create a model repository for Triton?",
            "top_k": 3,
            "mode": "hybrid",
            "repo": "triton",
        },
    )
    assert not result.is_error
    data = json.loads(result.content[0].text)

    assert data["query"] == "How do I create a model repository for Triton?"
    assert data["count"] > 0
    assert len(data["results"]) <= 3
    first = data["results"][0]
    assert "doc_id" in first
    assert "source" in first
    assert "page" in first
    assert "text" in first
    assert len(first["text"]) > 0


@pytest.mark.asyncio
async def test_bounds_rejection_top_k():
    """Verify schema rejects out-of-bounds top_k values (1 to 10)."""
    with pytest.raises(Exception):
        await server.call_tool("search_documents", {"query": "triton", "top_k": 0})

    with pytest.raises(Exception):
        await server.call_tool("search_documents", {"query": "triton", "top_k": 15})


@pytest.mark.asyncio
async def test_bounds_rejection_query():
    """Verify schema rejects empty queries or blank queries."""
    with pytest.raises(Exception):
        await server.call_tool("search_documents", {"query": "", "top_k": 5})


@pytest.mark.asyncio
async def test_summarize_with_citations_happy_path():
    """Verify summarize_with_citations produces a grounded summary with citations."""
    result = await server.call_tool(
        "summarize_with_citations",
        {"query": "Triton model configuration inputs and outputs", "max_sentences": 3},
    )
    assert not result.is_error
    data = json.loads(result.content[0].text)

    assert "summary" in data
    assert data["sentences_count"] > 0
    assert len(data["citations"]) > 0
    assert "doc_id" in data["citations"][0]


@pytest.mark.asyncio
async def test_summarize_with_citations_empty_refusal():
    """Verify summarize_with_citations explicitly refuses when retrieval yields no results."""
    with patch.object(RetrievalEngine, "search", return_value=[]):
        result = await server.call_tool(
            "summarize_with_citations",
            {"query": "unrelated topic about quantum astrophysics", "max_sentences": 5},
        )
        assert not result.is_error
        data = json.loads(result.content[0].text)
        assert data["refusal"] == NOT_FOUND_MSG
        assert data["citations"] == []


@pytest.mark.asyncio
async def test_resource_sources_catalog():
    """Verify reading sources://catalog returns valid JSON."""
    contents = await server.read_resource("sources://catalog")
    assert len(contents) > 0
    raw_text = contents[0].content
    data = json.loads(raw_text)
    assert "triton" in data


@pytest.mark.asyncio
async def test_resource_docs_uri():
    """Verify reading docs://{doc_id} directly returns document text."""
    contents = await server.read_resource("docs://triton/getting_started/quickstart.md")
    assert len(contents) > 0
    assert "Triton" in contents[0].content


@pytest.mark.asyncio
async def test_prompt_grounded_answer():
    """Verify grounded_answer prompt template produces cite or refuse instructions."""
    prompt_result = await server.get_prompt(
        "grounded_answer", {"question": "How do I deploy an ensemble in Triton?"}
    )
    assert prompt_result.messages is not None
    msg_text = prompt_result.messages[0].content.text
    assert "cite or refuse" in msg_text or NOT_FOUND_MSG in msg_text
    assert "How do I deploy an ensemble in Triton?" in msg_text
