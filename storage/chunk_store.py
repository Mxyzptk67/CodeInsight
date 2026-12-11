import json
from pathlib import Path

from shared.config import CHUNK_STORE_PATH


def save_chunks(repo_slug: str, chunks: list[dict]) -> None:
    """
    Save repository chunks as a JSON file.
    """
    CHUNK_STORE_PATH.mkdir(parents=True, exist_ok=True)
    chunk_file_path = (CHUNK_STORE_PATH/f"{repo_slug}.json")
    with open(chunk_file_path, "w", encoding="utf-8") as f:
        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

def load_chunks(repo_slug: str) -> list[dict]:
    """
    Load repository chunks from disk.
    """
    chunk_file = (
        CHUNK_STORE_PATH /
        f"{repo_slug}.json"
    )
    if not chunk_file.exists():
        raise FileNotFoundError(
            f"No chunk file found for repository '{repo_slug}'."
        )
    with open(chunk_file,"r",encoding="utf-8") as f:
        return json.load(f)


def chunks_exist(repo_slug: str) -> bool:
    """
    Check whether chunks have already been
    stored for a repository.
    """
    chunk_file = (
        CHUNK_STORE_PATH /
        f"{repo_slug}.json"
    )
    return chunk_file.exists()