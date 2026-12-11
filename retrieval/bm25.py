from rank_bm25 import BM25Okapi
import numpy as np
from models.retrieval_result import RetrievalResult
from storage.chunk_store import load_chunks
from shared.config import BM25_TOP_K

class BM25Retriever:
    def __init__(self, repo_slug: str):
        self.chunks = load_chunks(repo_slug)
        self.tokenized_chunks = self._tokenize_chunks()
        self.bm25 = BM25Okapi(self.tokenized_chunks)

    def _tokenize(self, text: str) -> list[str]:
        """
        Tokenize a piece of text.

        Currently uses simple whitespace tokenization.
        Can later be replaced with regex or a
        language-aware tokenizer.
        """
        return text.split()

    def _tokenize_chunks(self) -> list[list[str]]:
        """
        Tokenize all repository chunks.
        """
        return [self._tokenize(chunk["code_text"]) for chunk in self.chunks]

    def _convert_results(self,indices,scores) -> list[RetrievalResult]:
        results = []
        for idx in indices:
            chunk = self.chunks[idx]
            results.append(
                RetrievalResult(
                    chunk_id=chunk["id"],
                    code_text=chunk["code_text"],
                    file_path=chunk["file_path"],
                    function_name=chunk.get("function_name"),
                    start_line=chunk["start_line"],
                    end_line=chunk["end_line"],
                    score=float(scores[idx]),
                    source="bm25"
                )
            )
        return results

    def retrieve(self, query: str) -> list[RetrievalResult]:
        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:BM25_TOP_K]

        return self._convert_results(top_indices, scores)