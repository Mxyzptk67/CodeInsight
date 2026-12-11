from storage.chroma_store import get_collection, search_chunks
from shared.encoder import encode_query
from models.retrieval_result import RetrievalResult

class VectorRetriever:

    def __init__(self, repo_slug: str):
        self.collection = get_collection(repo_slug)

    def _convert_results(self,chroma_response: dict)->list[RetrievalResult]:
        results = []
        ids = chroma_response["ids"][0]
        documents = chroma_response["documents"][0]
        metadatas = chroma_response["metadatas"][0]
        distances = chroma_response["distances"][0]
        for chunk_id, document, metadata, distance in zip(ids,documents,metadatas,distances):
            similarity = 1-distance
            result = RetrievalResult(
                chunk_id=chunk_id,
                code_text=document,
                file_path=metadata["file_path"],
                function_name=metadata.get("function_name"),
                start_line=metadata["start_line"],
                end_line=metadata["end_line"],
                score=similarity,
                source="vector"
            )
            results.append(result)
        return results
    
    def retrieve(self, query: str) -> list[RetrievalResult]:
        query_embedding = encode_query(query)

        chroma_response = search_chunks(
            self.collection,
            query_embedding
        )

        return self._convert_results(chroma_response)