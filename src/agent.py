"""Bounded, traceable agent operations over the indexed documentation."""

import logging
from dataclasses import dataclass, field
from typing import List, Sequence

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

logger = logging.getLogger(__name__)

NOT_FOUND = "Not found in the indexed documentation."


@dataclass
class AgentResult:
    answer: str
    documents: List[Document] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)
    needs_clarification: bool = False


class DocumentationAgent:
    """Run bounded search, clarification, and grounded generation steps."""

    def __init__(
        self,
        retriever: Runnable,
        answer_chain: Runnable,
        code_chain: Runnable | None = None,
        max_steps: int = 3,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.retriever = retriever
        self.answer_chain = answer_chain
        self.code_chain = code_chain or answer_chain
        self.max_steps = max_steps

    def search_docs(
        self,
        query: str,
        repo_filter: str | None = None,
    ) -> List[Document]:
        documents = list(self.retriever.invoke(query))
        if repo_filter:
            documents = [
                document
                for document in documents
                if document.metadata.get("repo") == repo_filter
            ]
        logger.info(
            "agent.search query=%r repo_filter=%r results=%d",
            query,
            repo_filter,
            len(documents),
        )
        return documents

    def clarify(self, question: str, repo_filter: str | None = None) -> str | None:
        if repo_filter or not self._is_ambiguous(question):
            return None
        return (
            "Which documentation should I use: Triton Inference Server or "
            "TensorRT-LLM?"
        )

    def generate_code_sample(
        self,
        topic: str,
        context: Sequence[Document],
    ) -> str:
        if not context:
            return NOT_FOUND
        context_text = "\n\n".join(document.page_content for document in context)
        logger.info("agent.generate_code_sample topic=%r sources=%d", topic, len(context))
        return str(
            self.code_chain.invoke(
                {
                    "input": (
                        f"Write a concise Python code sample for: {topic}\n"
                        "Use only the supplied documentation. If it is insufficient, "
                        f"return exactly: {NOT_FOUND}"
                    ),
                    "context": context_text,
                }
            )
        )

    def run(
        self,
        question: str,
        repo_filter: str | None = None,
        code_topic: str | None = None,
    ) -> AgentResult:
        trace: List[str] = []
        clarification = self.clarify(question, repo_filter)
        if clarification:
            trace.append("clarify")
            logger.info("agent.step=clarify")
            return AgentResult(
                answer=clarification,
                trace=trace,
                needs_clarification=True,
            )

        trace.append("search_docs")
        documents = self.search_docs(question, repo_filter)
        if not documents:
            trace.append("not_found")
            logger.info("agent.step=not_found")
            return AgentResult(answer=NOT_FOUND, trace=trace)

        if len(trace) >= self.max_steps:
            return AgentResult(answer=NOT_FOUND, documents=documents, trace=trace)

        trace.append("generate_code_sample" if code_topic else "answer")
        logger.info("agent.step=%s", trace[-1])
        answer = (
            self.generate_code_sample(code_topic, documents)
            if code_topic
            else str(
                self.answer_chain.invoke(
                    {
                        "input": question,
                        "context": "\n\n".join(
                            document.page_content for document in documents
                        ),
                    }
                )
            )
        )
        return AgentResult(answer=answer, documents=documents, trace=trace)

    @staticmethod
    def _is_ambiguous(question: str) -> bool:
        normalized = question.lower()
        return any(
            phrase in normalized
            for phrase in ("how do i deploy", "how do i serve", "deployment")
        )


def create_code_chain(llm: Runnable) -> Runnable:
    """Create a grounded code-generation chain from a chat model."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Generate code only from the supplied documentation. "
                "Do not invent APIs or configuration. If the context is insufficient, "
                f"return exactly: {NOT_FOUND}",
            ),
            ("human", "{input}\n\nDocumentation:\n{context}"),
        ]
    )
    return prompt | llm | StrOutputParser()
