from abc import ABC, abstractmethod

from models.retrieval_result import RetrievalResult


class FusionStrategy(ABC):
    """
    Abstract base class for all fusion strategies.
    """

    @abstractmethod
    def fuse(
        self,
        vector_results: list[RetrievalResult],
        bm25_results: list[RetrievalResult]
    ) -> list[RetrievalResult]:
        """
        Merge multiple retrieval result lists into a
        single ranked list.
        """
        pass