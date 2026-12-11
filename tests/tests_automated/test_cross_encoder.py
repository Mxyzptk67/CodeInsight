import reranker.cross_encoder as reranker_module
from models.retrieval_result import RetrievalResult

def create_result(
    chunk_id: str,
    code_text: str,
    score: float = 0.0,
    source: str = "hybrid"
) -> RetrievalResult:

    return RetrievalResult(
        chunk_id=chunk_id,
        code_text=code_text,
        file_path=f"{chunk_id}.py",
        function_name="test_function",
        start_line=1,
        end_line=10,
        score=score,
        source=source
    )


class FakeCrossEncoder:
    def __init__(self, model_name):
        self.model_name = model_name
        self.received_pairs = None

    def predict(self, pairs):
        self.received_pairs = pairs
        return [
            0.3,
            0.9,
            0.6
        ]

def test_cross_encoder_initializes_model(monkeypatch):
    monkeypatch.setattr(reranker_module, "CrossEncoder", FakeCrossEncoder)
    reranker = reranker_module.CrossEncoderReranker()
    assert isinstance(reranker.model,FakeCrossEncoder)

def test_reranker_creates_correct_pairs(monkeypatch):
    monkeypatch.setattr(reranker_module, "CrossEncoder", FakeCrossEncoder)
    reranker = reranker_module.CrossEncoderReranker()
    results = [
        create_result(
            "chunk_1",
            "def first_function(): pass"
        ),
        create_result(
            "chunk_2",
            "def second_function(): pass"
        ),
        create_result(
            "chunk_3",
            "def third_function(): pass"
        )
    ]

    query = "find the relevant function"

    reranker.rerank(query,results)

    assert reranker.model.received_pairs == [
        (
            query,
            "def first_function(): pass"
        ),
        (
            query,
            "def second_function(): pass"
        ),
        (
            query,
            "def third_function(): pass"
        )
    ]


def test_reranker_assigns_model_scores(monkeypatch):
    monkeypatch.setattr(reranker_module,"CrossEncoder",FakeCrossEncoder)
    reranker = reranker_module.CrossEncoderReranker()
    results = [
        create_result("chunk_1", "code one"),
        create_result("chunk_2", "code two"),
        create_result("chunk_3", "code three")
    ]
    reranked = reranker.rerank("test query", results)
    scores = sorted(result.score for result in reranked)

    assert scores == [
        0.3,
        0.6,
        0.9
    ]


def test_reranker_sorts_by_descending_score(monkeypatch):
    monkeypatch.setattr(reranker_module, "CrossEncoder", FakeCrossEncoder)
    reranker = reranker_module.CrossEncoderReranker()
    results = [
        create_result("chunk_1", "code one"),
        create_result("chunk_2", "code two"),
        create_result("chunk_3", "code three")
    ]
    reranked = reranker.rerank("test query", results)
    assert [
        result.chunk_id
        for result in reranked
    ] == [
        "chunk_2",
        "chunk_3",
        "chunk_1"
    ]


def test_reranker_sets_source(monkeypatch):
    monkeypatch.setattr(reranker_module, "CrossEncoder", FakeCrossEncoder)
    reranker = reranker_module.CrossEncoderReranker()

    results = [
        create_result("chunk_1", "code one"),
        create_result("chunk_2", "code two"),
        create_result("chunk_3", "code three")
    ]

    reranked = reranker.rerank(
        "test query",
        results
    )

    assert all(
        result.source == "reranker"
        for result in reranked
    )


def test_reranker_does_not_mutate_original_results(monkeypatch):
    monkeypatch.setattr(reranker_module, "CrossEncoder", FakeCrossEncoder)
    reranker = reranker_module.CrossEncoderReranker()

    results = [
        create_result(
            "chunk_1",
            "code one",
            score=10.0
        ),
        create_result(
            "chunk_2",
            "code two",
            score=20.0
        ),
        create_result(
            "chunk_3",
            "code three",
            score=30.0
        )
    ]

    reranked = reranker.rerank("test query", results)

    assert results[0].score == 10.0
    assert results[1].score == 20.0
    assert results[2].score == 30.0

    assert all(
        result.source == "hybrid"
        for result in results
    )

    assert all(
        result.source == "reranker"
        for result in reranked
    )