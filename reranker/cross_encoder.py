from dataclasses import replace
from sentence_transformers import CrossEncoder
from models.retrieval_result import RetrievalResult
from shared.config import CROSS_ENCODER_MODEL

class CrossEncoderReranker:
    def __init__(self):
        self.model = CrossEncoder(CROSS_ENCODER_MODEL)

    def rerank(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        pairs = [
            (
                query,
                result.code_text
            )
            for result in results
        ]

        scores = self.model.predict(pairs)
        reranked = []

        for result, score in zip(results,scores):
            reranked.append(
                replace(
                    result,
                    score=float(score),
                    source="reranker"
                )
            )

        reranked.sort(
            key=lambda result: result.score,
            reverse=True
        )

        return reranked