import retrieval.bm25 as bm25_module

def sample_chunks():
    return [
        {
            "id": "chunk_1",
            "code_text": (
                "requests get url "
                "def send_request(): "
                "response return response"
            ),
            "file_path": "api.py",
            "function_name": "send_request",
            "start_line": 1,
            "end_line": 4
        },
        {
            "id": "chunk_2",
            "code_text": (
                "calculate sum numbers "
                "def calculate_sum(): "
                "return result"
            ),
            "file_path": "math_utils.py",
            "function_name": "calculate_sum",
            "start_line": 1,
            "end_line": 2
        },
        {
            "id": "chunk_3",
            "code_text": (
                "read file path "
                "def read_file(): "
                "open file return content"
            ),
            "file_path": "file_utils.py",
            "function_name": "read_file",
            "start_line": 1,
            "end_line": 3
        }
    ]


def test_bm25_loads_repository_chunks(
    monkeypatch
):

    chunks = sample_chunks()

    monkeypatch.setattr(
        bm25_module,
        "load_chunks",
        lambda repo_slug: chunks
    )

    retriever = bm25_module.BM25Retriever(
        "test_repo"
    )

    assert retriever.chunks == chunks


def test_bm25_tokenizes_chunks(
    monkeypatch
):

    chunks = sample_chunks()

    monkeypatch.setattr(
        bm25_module,
        "load_chunks",
        lambda repo_slug: chunks
    )

    retriever = bm25_module.BM25Retriever(
        "test_repo"
    )

    assert retriever.tokenized_chunks == [
        chunk["code_text"].split()
        for chunk in chunks
    ]


def test_bm25_retrieves_relevant_chunk_first(
    monkeypatch
):

    chunks = sample_chunks()

    monkeypatch.setattr(
        bm25_module,
        "load_chunks",
        lambda repo_slug: chunks
    )

    retriever = bm25_module.BM25Retriever(
        "test_repo"
    )

    results = retriever.retrieve(
        "requests get url"
    )

    assert results[0].chunk_id == "chunk_1"


def test_bm25_returns_retrieval_result_objects(
    monkeypatch
):

    chunks = sample_chunks()

    monkeypatch.setattr(
        bm25_module,
        "load_chunks",
        lambda repo_slug: chunks
    )

    retriever = bm25_module.BM25Retriever(
        "test_repo"
    )

    results = retriever.retrieve(
        "calculate sum"
    )

    first_result = results[0]

    assert first_result.chunk_id == "chunk_2"
    assert first_result.file_path == "math_utils.py"
    assert first_result.function_name == "calculate_sum"
    assert first_result.start_line == 1
    assert first_result.end_line == 2
    assert first_result.source == "bm25"

    assert isinstance(
        first_result.score,
        float
    )