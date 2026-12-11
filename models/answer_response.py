from dataclasses import dataclass
from models.retrieval_result import RetrievalResult

@dataclass
class AnswerResponse:
    answer: str
    sources: list[RetrievalResult]