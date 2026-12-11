from dataclasses import replace
from fusion.base import FusionStrategy
from models.retrieval_result import RetrievalResult
from shared.config import RRF_K


class RRFFusion(FusionStrategy):
    """
    Implements Reciprocal Rank Fusion (RRF).

    RRF combines multiple ranked retrieval result lists by
    assigning each result a score based on its rank in each list.

    Score = Σ (1 / (k + rank))
    """
    def __init__(self, k: int = RRF_K):
        self.k = k
    
    def _compute_rrf_score(self, rank: int) -> float:
        """
        Compute the Reciprocal Rank Fusion score
        for a given 1-based rank.
        """

        return 1.0 / (self.k + rank)
    
    def _add_results(self, accumulator: dict, results: list[RetrievalResult]) -> None:
        """
        Add one ranked result list into the RRF accumulator.
        """

        for rank, result in enumerate(results, start=1):
            rrf_score = self._compute_rrf_score(rank)
            if result.chunk_id not in accumulator:
                accumulator[result.chunk_id] = {
                    "result": result,
                    "score": rrf_score
                }
            else:
                accumulator[result.chunk_id]["score"] += rrf_score
    
    def fuse(self, vector_results: list[RetrievalResult], bm25_results: list[RetrievalResult]) -> list[RetrievalResult]:
        accumulator = {}
        self._add_results(accumulator,vector_results)
        self._add_results(accumulator,bm25_results)
        
        fused_results = []
        for item in accumulator.values():
            result = item["result"]
            fused_score = item["score"]
            fused_results.append(
                replace(
                    result,
                    score=fused_score,
                    source="hybrid"
                )
            )
        fused_results.sort(key=lambda result: result.score, reverse=True)

        return fused_results