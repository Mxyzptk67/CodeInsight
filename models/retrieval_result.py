from dataclasses import dataclass
from typing import Optional


@dataclass
class RetrievalResult:
    """
    Represents one retrieved code chunk irrespective
    of the retrieval algorithm.
    """
    chunk_id: str
    code_text: str
    file_path: str
    function_name: Optional[str]
    start_line: int
    end_line: int
    score: float
    source: str    # "vector", "bm25", "hybrid"