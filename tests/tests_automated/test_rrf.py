from models.retrieval_result import RetrievalResult
from fusion.rrf import RRFFusion
from shared.config import RRF_K

def make_result(chunk_id: str) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        code_text=f"code for {chunk_id}",
        file_path=f"{chunk_id}.py",
        function_name=None,
        start_line=1,
        end_line=10,
        score=0.0,
        source="test"
    )

def test_rrf_favors_chunks_present_in_both_rankings():
    vector_results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
    ]
    bm25_results = [
        make_result("B"),
        make_result("D"),
        make_result("E"),
    ]
    fusion = RRFFusion(k=60)
    results = fusion.fuse(
        vector_results,
        bm25_results
    )

    # B appears in both rankings,
    # so it should receive the highest RRF score.
    assert results[0].chunk_id == "B"

    # Verify that all unique chunks are present.
    assert {
        result.chunk_id
        for result in results
    } == {"A", "B", "C", "D", "E"}

def test_rrf_score_is_calculated_correctly():
    result = make_result("A")
    fusion = RRFFusion(k=RRF_K)
    results = fusion.fuse(
        [result],
        []
    )
    expected_score = 1 / 61
    assert results[0].score == expected_score

def test_rrf_sets_source_to_hybrid():
    result = make_result("A")
    fusion = RRFFusion(k=60)
    results = fusion.fuse(
        [result],
        []
    )
    assert results[0].source == "hybrid"