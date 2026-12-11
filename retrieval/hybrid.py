from fusion.base import FusionStrategy

from retrieval.vector import VectorRetriever
from retrieval.bm25 import BM25Retriever

from models.retrieval_result import RetrievalResult


class HybridRetriever:

    def __init__(self, repo_slug: str, fusion_strategy: FusionStrategy):
        self.vector_retriever = VectorRetriever(repo_slug)
        self.bm25_retriever = BM25Retriever(repo_slug)
        self.fusion_strategy = fusion_strategy

    def retrieve(self, query: str) -> list[RetrievalResult]:
        vector_results = (self.vector_retriever.retrieve(query))

        bm25_results = (self.bm25_retriever.retrieve(query))

        hybrid_results = (
            self.fusion_strategy.fuse(
                vector_results,
                bm25_results
            )
        )

        return hybrid_results