import pytest
import storage.chunk_store as chunk_store

@pytest.fixture
def sample_chunks():
    return [
        {
            "id": "chunk_1",
            "code_text": "def hello():\n    return 'hello'",
            "file_path": "example.py",
            "function_name": "hello",
            "start_line": 1,
            "end_line": 2
        },
        {
            "id": "chunk_2",
            "code_text": "def goodbye():\n    return 'goodbye'",
            "file_path": "example.py",
            "function_name": "goodbye",
            "start_line": 4,
            "end_line": 5
        }
    ]


def test_save_and_load_chunks(tmp_path, monkeypatch, sample_chunks):
    monkeypatch.setattr(chunk_store,"CHUNK_STORE_PATH",tmp_path)
    repo_name = "test_repo"
    chunk_store.save_chunks(
        repo_name,
        sample_chunks
    )

    loaded_chunks = chunk_store.load_chunks(
        repo_name
    )

    assert loaded_chunks == sample_chunks


def test_chunks_exist_returns_false_before_saving(tmp_path, monkeypatch):
    monkeypatch.setattr(
        chunk_store,
        "CHUNK_STORE_PATH",
        tmp_path
    )
    assert chunk_store.chunks_exist("test_repo") is False

def test_chunks_exist_returns_true_after_saving(
    tmp_path,
    monkeypatch,
    sample_chunks
):

    monkeypatch.setattr(
        chunk_store,
        "CHUNK_STORE_PATH",
        tmp_path
    )

    repo_name = "test_repo"

    chunk_store.save_chunks(
        repo_name,
        sample_chunks
    )

    assert chunk_store.chunks_exist(
        repo_name
    ) is True


def test_load_chunks_raises_error_for_missing_repository(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        chunk_store,
        "CHUNK_STORE_PATH",
        tmp_path
    )

    with pytest.raises(FileNotFoundError):

        chunk_store.load_chunks(
            "nonexistent_repo"
        )