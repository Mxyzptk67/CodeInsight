import retrieval.hybrid as hybrid_module

from models.retrieval_result import RetrievalResult


def create_result(
    chunk_id: str,
    score: float = 1.0,
    source: str = "test"
) -> RetrievalResult:

    return RetrievalResult(
        chunk_id=chunk_id,
        code_text=f"code for {chunk_id}",
        file_path=f"{chunk_id}.py",
        function_name="test_function",
        start_line=1,
        end_line=5,
        score=score,
        source=source
    )


class FakeVectorRetriever:

    def __init__(self, repo_slug):
        self.repo_slug = repo_slug
        self.received_query = None

    def retrieve(self, query):
        self.received_query = query

        return [
            create_result(
                "vector_chunk",
                score=0.9,
                source="vector"
            )
        ]


class FakeBM25Retriever:

    def __init__(self, repo_slug):
        self.repo_slug = repo_slug
        self.received_query = None

    def retrieve(self, query):
        self.received_query = query

        return [
            create_result(
                "bm25_chunk",
                score=8.5,
                source="bm25"
            )
        ]


class FakeFusionStrategy:

    def __init__(self):
        self.vector_results = None
        self.bm25_results = None

    def fuse(
        self,
        vector_results,
        bm25_results
    ):
        self.vector_results = vector_results
        self.bm25_results = bm25_results

        return vector_results + bm25_results


def test_hybrid_retriever_initializes_retrievers(
    monkeypatch
):

    monkeypatch.setattr(
        hybrid_module,
        "VectorRetriever",
        FakeVectorRetriever
    )

    monkeypatch.setattr(
        hybrid_module,
        "BM25Retriever",
        FakeBM25Retriever
    )

    fusion_strategy = FakeFusionStrategy()

    retriever = hybrid_module.HybridRetriever(
        repo_slug="test_repo",
        fusion_strategy=fusion_strategy
    )

    assert isinstance(
        retriever.vector_retriever,
        FakeVectorRetriever
    )

    assert isinstance(
        retriever.bm25_retriever,
        FakeBM25Retriever
    )

    assert (
        retriever.vector_retriever.repo_slug
        == "test_repo"
    )

    assert (
        retriever.bm25_retriever.repo_slug
        == "test_repo"
    )


def test_hybrid_retriever_passes_query_to_both_retrievers(
    monkeypatch
):

    monkeypatch.setattr(
        hybrid_module,
        "VectorRetriever",
        FakeVectorRetriever
    )

    monkeypatch.setattr(
        hybrid_module,
        "BM25Retriever",
        FakeBM25Retriever
    )

    fusion_strategy = FakeFusionStrategy()

    retriever = hybrid_module.HybridRetriever(
        repo_slug="test_repo",
        fusion_strategy=fusion_strategy
    )

    query = "function that sends HTTP requests"

    retriever.retrieve(query)

    assert (
        retriever.vector_retriever.received_query
        == query
    )

    assert (
        retriever.bm25_retriever.received_query
        == query
    )


def test_hybrid_retriever_passes_results_to_fusion(
    monkeypatch
):

    monkeypatch.setattr(
        hybrid_module,
        "VectorRetriever",
        FakeVectorRetriever
    )

    monkeypatch.setattr(
        hybrid_module,
        "BM25Retriever",
        FakeBM25Retriever
    )

    fusion_strategy = FakeFusionStrategy()

    retriever = hybrid_module.HybridRetriever(
        repo_slug="test_repo",
        fusion_strategy=fusion_strategy
    )

    retriever.retrieve(
        "test query"
    )

    assert len(
        fusion_strategy.vector_results
    ) == 1

    assert (
        fusion_strategy.vector_results[0].chunk_id
        == "vector_chunk"
    )

    assert len(
        fusion_strategy.bm25_results
    ) == 1

    assert (
        fusion_strategy.bm25_results[0].chunk_id
        == "bm25_chunk"
    )


def test_hybrid_retriever_returns_fused_results(
    monkeypatch
):

    monkeypatch.setattr(
        hybrid_module,
        "VectorRetriever",
        FakeVectorRetriever
    )

    monkeypatch.setattr(
        hybrid_module,
        "BM25Retriever",
        FakeBM25Retriever
    )

    fusion_strategy = FakeFusionStrategy()

    retriever = hybrid_module.HybridRetriever(
        repo_slug="test_repo",
        fusion_strategy=fusion_strategy
    )

    results = retriever.retrieve(
        "test query"
    )

    assert len(results) == 2

    assert (
        results[0].chunk_id
        == "vector_chunk"
    )

    assert (
        results[1].chunk_id
        == "bm25_chunk"
    )