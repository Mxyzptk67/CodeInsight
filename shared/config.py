import re
import os
from dotenv import load_dotenv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv()

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

CHROMA_DB_PATH = PROJECT_ROOT/"data"/"chroma"

COLLECTION_NAME_PREFIX = "codeinsight_"


def repo_slug(repo_url: str) -> str:
    """
    Convert GitHub URL into a filesystem-safe repo name.

    Example:
    https://github.com/psf/requests
    -> requests
    """

    repo_name = repo_url.rstrip("/").split("/")[-1]

    repo_name = re.sub(r"[^a-zA-Z0-9_-]", "_", repo_name)

    return repo_name.lower()

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

VECTOR_TOP_K = 5
BM25_TOP_K = 5
RRF_K = 60

CHUNK_STORE_PATH = (
    PROJECT_ROOT /
    "data" /
    "chunks"
)

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")