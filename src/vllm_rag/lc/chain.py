"""A question-answering chain in LangChain Expression Language (LCEL).

    question -> hybrid retrieval per source group -> numbered sources -> prompt -> chat model -> text

This is a demonstration of the chain, not the evaluated answer pipeline: `rag/answer.py` has
the version-aware prompts, citation checks and abstention that the answer evals measure.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from . import pipeline as P

SYSTEM = (
    "You answer questions about vLLM using only the numbered sources. Cite the sources you use "
    "as [1], [2]. If the sources do not answer the question, say so instead of guessing."
)
PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM), ("human", "Sources:\n{sources}\n\nQuestion: {question}")]
)
PER_GROUP = {"docs": 3, "threads": 3, "release_notes": 2}


def one_per_record(docs: Sequence[Document], n: int) -> list[Document]:
    seen: set[str] = set()
    out = []
    for d in docs:
        if d.metadata["record_id"] not in seen:
            seen.add(d.metadata["record_id"])
            out.append(d)
    return out[:n]


def format_sources(docs: Sequence[Document], chars: int = 1200) -> str:
    return "\n\n".join(
        f"[{i}] {d.metadata['title']} ({d.metadata['url']})\n{d.page_content[:chars]}"
        for i, d in enumerate(docs, 1)
    )


def per_group_retriever(
    retrievers: dict[str, BaseRetriever], per_group: dict[str, int] = PER_GROUP
) -> Runnable:
    """Runs one retriever per source group and concatenates their best records."""

    def retrieve(question: str) -> list[Document]:
        return [d for g, r in retrievers.items() for d in one_per_record(r.invoke(question), per_group[g])]

    return RunnableLambda(retrieve)


def hybrid_retrievers(docs: Sequence[Document], chroma, depth: int = 50) -> dict[str, BaseRetriever]:
    tokenizer = P.stemmed_tokenizer()
    return {
        g: P.ensemble(
            P.bm25_retriever([d for d in docs if d.metadata["group"] == g], depth, tokenizer),
            P.dense_retriever(chroma, g, (), depth),
        )
        for g in P.GROUPS
    }


def answer_chain(retriever: Runnable, llm: BaseChatModel) -> Runnable:
    """Returns {"sources": [Document], "answer": str} for a question string."""
    generate = (
        {"sources": lambda x: format_sources(x["sources"]), "question": lambda x: x["question"]}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return {"sources": retriever, "question": RunnablePassthrough()} | RunnablePassthrough.assign(
        answer=generate
    )
