import retrieval.vector as vector_module

def sample_chroma_response():
    return {
        "ids": [
            [
                "chunk_1",
                "chunk_2"
            ]
        ],
        "documents": [
            [
                "def send_request(url): return requests.get(url)",
                "def calculate_sum(a, b): return a + b"
            ]
        ],
        "metadatas": [
            [
                {
                    "file_path": "api.py",
                    "function_name": "send_request",
                    "start_line": 1,
                    "end_line": 2
                },
                {
                    "file_path": "math_utils.py",
                    "function_name": "calculate_sum",
                    "start_line": 5,
                    "end_line": 6
                }
            ]
        ],
        "distances": [
            [
                0.2,
                0.4
            ]
        ]
    }


def test_vector_retriever_gets_collection(monkeypatch):
    fake_collection = object()
    monkeypatch.setattr(
        vector_module,
        "get_collection",
        lambda repo_slug: fake_collection
    )
    retriever = vector_module.VectorRetriever("test_repo")
    assert retriever.collection is fake_collection


def test_vector_retriever_encodes_query_and_searches(monkeypatch):
    fake_collection = object()
    query = "function that sends HTTP requests"
    fake_embedding = [
        0.1,
        0.2,
        0.3
    ]
    captured = {}
    monkeypatch.setattr(
        vector_module,
        "get_collection",
        lambda repo_slug: fake_collection
    )
    monkeypatch.setattr(
        vector_module,
        "encode_query",
        lambda q: (
            captured.update(
                {"query": q}
            )
            or fake_embedding
        )
    )
    monkeypatch.setattr(
        vector_module,
        "search_chunks",
        lambda collection, embedding: (
            captured.update(
                {
                    "collection": collection,
                    "embedding": embedding
                }
            )
            or sample_chroma_response()
        )
    )

    retriever = vector_module.VectorRetriever("test_repo")
    retriever.retrieve(query)
    assert captured["query"] == query

    assert (
        captured["collection"]
        is fake_collection
    )

    assert (
        captured["embedding"]
        == fake_embedding
    )


def test_vector_retriever_converts_chroma_results(monkeypatch):
    fake_collection = object()
    monkeypatch.setattr(
        vector_module,
        "get_collection",
        lambda repo_slug: fake_collection
    )
    retriever = vector_module.VectorRetriever("test_repo")
    results = retriever._convert_results(sample_chroma_response())
    assert len(results) == 2
    first_result = results[0]
    assert first_result.chunk_id == "chunk_1"
    assert (
        first_result.code_text
        == "def send_request(url): return requests.get(url)"
    )
    assert (first_result.file_path == "api.py")
    assert (first_result.function_name == "send_request")
    assert first_result.start_line == 1
    assert first_result.end_line == 2
    assert first_result.score == 0.8
    assert first_result.source == "vector"

def test_vector_retriever_handles_missing_function_name(monkeypatch):
    fake_collection = object()
    monkeypatch.setattr(
        vector_module,
        "get_collection",
        lambda repo_slug: fake_collection
    )
    retriever = vector_module.VectorRetriever("test_repo")
    chroma_response = sample_chroma_response()
    del chroma_response["metadatas"][0][0]["function_name"]
    results = retriever._convert_results(chroma_response)
    assert (results[0].function_name is None)