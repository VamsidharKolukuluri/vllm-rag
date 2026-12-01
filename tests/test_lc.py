"""The LangChain pipeline on a tiny corpus, with a hashed bag-of-words encoder instead of bge."""

import zlib

import numpy as np
import pytest

pytest.importorskip("langchain_chroma")
pytest.importorskip("langchain_community")

from langchain_core.embeddings import Embeddings  # noqa: E402

from vllm_rag.lc import evals as E  # noqa: E402
from vllm_rag.lc import pipeline as P  # noqa: E402


class HashedWords(Embeddings):
    calls = 0

    def embed_documents(self, texts):
        HashedWords.calls += len(texts)
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace("-", " ").split():
                out[i, zlib.crc32(w.encode()) % 64] += 1
        return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def chunk(cid, source, text, path=None, versions=()):
    return {"chunk_id": f"{cid}#000", "record_id": cid, "source_type": source, "text": text, "path": path,
            "versions": list(versions), "title": cid, "url": f"https://example.test/{cid}"}  # fmt: skip


CHUNKS = [
    chunk("docs:engine", "docs", "Engine arguments: max-num-seqs sets how many sequences run at once", "docs/engine_args.md", ["0.30.0"]),
    chunk("docs:quant", "docs", "Quantization guide for AWQ and GPTQ models", "docs/quantization.md"),
    chunk("issue:1", "issue", "Crash when max-num-seqs is larger than the batch running limit"),
    chunk("issue:2", "issue", "Streaming tool calls drop the final delta for harmony models"),
    chunk("discussion:3", "discussion", "How do I serve quantized AWQ models with tool calls"),
    chunk("release:0.31.0", "release_notes", "Fixed the streaming tool calls delta for harmony models"),
]  # fmt: skip


@pytest.fixture()
def built(tmp_path):
    docs = P.to_documents(CHUNKS)
    vectors = np.asarray(HashedWords().embed_documents([c["text"] for c in CHUNKS]), dtype=np.float32)
    HashedWords.calls = 0
    emb = P.ReusedEmbeddings(HashedWords(), [c["text"] for c in CHUNKS], vectors)
    return docs, emb, P.build_chroma(tmp_path / "chroma", docs, emb)


def test_documents_carry_what_scoring_and_filtering_need():
    docs = P.to_documents(CHUNKS)
    assert [d.metadata["chunk_idx"] for d in docs] == list(range(len(CHUNKS)))
    assert [d.metadata["group"] for d in docs] == [
        "docs",
        "docs",
        "threads",
        "threads",
        "threads",
        "release_notes",
    ]
    assert docs[2].metadata["path"] == "" and docs[0].metadata["versions"] == "0.30.0"


def test_store_is_filled_from_the_existing_vectors_and_reopens_without_rebuilding(built, tmp_path):
    docs, emb, store = built
    assert store._collection.count() == len(CHUNKS)
    assert emb.reused == len(CHUNKS) and emb.computed == 0 and HashedWords.calls == 0
    again = P.build_chroma(tmp_path / "chroma", docs, emb)
    assert again._collection.count() == len(CHUNKS) and emb.reused == len(CHUNKS), "second build is a no-op"
    assert P.build_stats(tmp_path / "chroma")["reused"] == len(CHUNKS)


def test_dense_retriever_filters_by_source_group_and_excluded_record(built):
    _, _, store = built
    q = "streaming tool calls delta harmony"
    assert P.chunk_ids(P.dense_retriever(store, None, (), 2).invoke(q))[0] in (3, 5)
    only_notes = P.dense_retriever(store, "release_notes", (), 5).invoke(q)
    assert [d.metadata["record_id"] for d in only_notes] == ["release:0.31.0"]
    threads = P.dense_retriever(store, "threads", ["issue:2"], 5).invoke(q)
    assert {d.metadata["group"] for d in threads} == {"threads"}
    assert "issue:2" not in [d.metadata["record_id"] for d in threads]
    assert P.chroma_filter(None) is None and P.chroma_filter("docs") == {"group": "docs"}


def test_bm25_default_tokenizer_misses_what_stemming_finds():
    docs = P.to_documents(CHUNKS)
    q = "quantize model"  # the corpus says "quantized" / "quantization" and "models"
    plain = P.bm25_retriever(docs, 6).vectorizer.get_scores(q.split())
    stemmed = P.bm25_retriever(docs, 6, P.stemmed_tokenizer())
    assert max(plain) == 0, "str.split matches whole words only"
    assert P.chunk_ids(stemmed.invoke(q))[0] in (1, 4)


def test_exclusion_wrapper_drops_the_questions_own_record_and_cuts_depth():
    lexical = P.bm25_retriever(P.to_documents(CHUNKS), 6, P.stemmed_tokenizer())
    q = "streaming tool calls harmony"
    assert P.chunk_ids(lexical.invoke(q))[0] in (3, 5)
    guarded = P.WithoutRecords(inner=lexical, exclude=frozenset({"issue:2"}), depth=2).invoke(q)
    assert len(guarded) == 2 and "issue:2" not in [d.metadata["record_id"] for d in guarded]


def test_ensemble_invoke_equals_fusing_the_two_cached_lists(built):
    docs, _, store = built
    q = "max-num-seqs crash"
    lexical = P.WithoutRecords(inner=P.bm25_retriever(docs, 6, P.stemmed_tokenizer()), depth=6)
    dense = P.WithoutRecords(inner=P.dense_retriever(store, None, (), 6), depth=6)
    hybrid = P.ensemble(lexical, dense, rrf_k=60)
    fused = hybrid.weighted_reciprocal_rank([lexical.invoke(q), dense.invoke(q)])
    assert P.chunk_ids(hybrid.invoke(q)) == P.chunk_ids(fused)
    assert P.chunk_ids(fused)[0] == 2, "the issue both retrievers rank first wins"


def test_compare_pairs_each_langchain_retriever_with_its_hand_built_counterpart():
    def row(retriever, item, mrr):
        return {"set": "s", "retriever": retriever, "variant": "mixed", "item": item,
                "metrics": {"recall@1": mrr, "recall@5": 1.0, "recall@10": 1.0, "mrr@10": mrr}}  # fmt: skip

    ours = [row("bm25(default)", "a", 0.5), row("bm25(default)", "b", 1.0), row("dense", "a", 1.0)]
    theirs = [row("bm25", "a", 1.0), row("bm25", "b", 1.0)]
    out = E.compare(ours, theirs, seed=13)["s"]["mixed"]
    assert out["bm25(default)"]["delta"]["mrr@10"]["mean"] == -0.25
    assert out["bm25(default)"]["hand_built"]["mrr@10"]["mean"] == 1.0
    assert out["dense"]["unpaired"] == 1 and "delta" not in out["dense"], "no pairing without the same items"


def test_answer_chain_numbers_the_sources_and_passes_them_to_the_model(built):
    from langchain_core.language_models import FakeListChatModel

    from vllm_rag.lc import chain as C

    docs, _, store = built
    seen = []

    class Recording(FakeListChatModel):
        def _call(self, messages, *args, **kwargs):
            seen.append(messages)
            return super()._call(messages, *args, **kwargs)

    retriever = C.per_group_retriever(
        C.hybrid_retrievers(docs, store, depth=6), {"docs": 1, "threads": 2, "release_notes": 1}
    )
    out = C.answer_chain(retriever, Recording(responses=["Upgrade to 0.31.0 [4]."])).invoke(
        "streaming tool calls drop the final delta"
    )
    assert out["answer"] == "Upgrade to 0.31.0 [4]."
    assert [d.metadata["group"] for d in out["sources"]] == ["docs", "threads", "threads", "release_notes"]
    human = seen[0][1].content
    assert "[4] release:0.31.0 (https://example.test/release:0.31.0)" in human
    assert human.endswith("Question: streaming tool calls drop the final delta")
