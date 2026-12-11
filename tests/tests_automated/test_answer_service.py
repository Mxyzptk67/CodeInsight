import services.answer_service as service_module
from models.retrieval_result import RetrievalResult
from models.answer_response import AnswerResponse

def create_result(chunk_id: str, score: float = 1.0) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        code_text=f"code for {chunk_id}",
        file_path=f"{chunk_id}.py",
        function_name="test_function",
        start_line=1,
        end_line=10,
        score=score,
        source="test"
    )


class FakeFusionStrategy:
    pass

class FakeHybridRetriever:
    def __init__(self, repo_slug, fusion_strategy):
        self.repo_slug = repo_slug
        self.fusion_strategy = fusion_strategy
        self.received_query = None

    def retrieve(self, query):
        self.received_query = query
        return [
            create_result("chunk_1"),
            create_result("chunk_2")
        ]

class FakeCrossEncoderReranker:
    def __init__(self):
        self.received_query = None
        self.received_results = None
    
    def rerank(self, query, results):
        self.received_query = query
        self.received_results = results
        return list(reversed(results))

class FakePromptBuilder:
    def __init__(self):
        self.received_query = None
        self.received_results = None

    def build_prompt(self, query, results):
        self.received_query = query
        self.received_results = results
        return f"PROMPT: {query}"

class FakeGroqClient:
    def __init__(self):
        self.received_prompt = None
    
    def generate(self, prompt):
        self.received_prompt = prompt
        return "This is the generated answer."

def test_answer_service_initializes_dependencies(monkeypatch):
    monkeypatch.setattr(service_module, "RRFFusion", FakeFusionStrategy)
    monkeypatch.setattr(service_module, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(service_module, "CrossEncoderReranker", FakeCrossEncoderReranker)
    monkeypatch.setattr(service_module, "PromptBuilder", FakePromptBuilder)
    monkeypatch.setattr(service_module, "GroqClient", FakeGroqClient)

    service = service_module.AnswerService("test_repo")

    assert isinstance(service.retriever, FakeHybridRetriever)
    assert isinstance(service.reranker, FakeCrossEncoderReranker)
    assert isinstance(service.prompt_builder, FakePromptBuilder)
    assert isinstance(service.llm, FakeGroqClient)
    assert (service.retriever.repo_slug == "test_repo")

def test_answer_service_sends_query_to_retriever(monkeypatch):
    monkeypatch.setattr(service_module, "RRFFusion", FakeFusionStrategy)
    monkeypatch.setattr(service_module, "HybridRetriever",FakeHybridRetriever)
    monkeypatch.setattr(service_module, "CrossEncoderReranker", FakeCrossEncoderReranker)
    monkeypatch.setattr(service_module, "PromptBuilder", FakePromptBuilder)
    monkeypatch.setattr(service_module, "GroqClient", FakeGroqClient)

    service = service_module.AnswerService("test_repo")
    query = "How does authentication work?"
    service.answer(query)

    assert (service.retriever.received_query == query)

def test_answer_service_passes_retrieved_results_to_reranker(monkeypatch):
    monkeypatch.setattr(service_module, "RRFFusion", FakeFusionStrategy)
    monkeypatch.setattr(service_module, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(service_module, "CrossEncoderReranker", FakeCrossEncoderReranker)
    monkeypatch.setattr(service_module, "PromptBuilder", FakePromptBuilder)
    monkeypatch.setattr(service_module, "GroqClient", FakeGroqClient)

    service = service_module.AnswerService("test_repo")
    service.answer("test query")
    received_results = service.reranker.received_results

    assert len(received_results) == 2
    assert (received_results[0].chunk_id == "chunk_1")
    assert (received_results[1].chunk_id == "chunk_2")

def test_answer_service_passes_reranked_results_to_prompt_builder(monkeypatch):
    monkeypatch.setattr(service_module, "RRFFusion", FakeFusionStrategy)
    monkeypatch.setattr(service_module, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(service_module, "CrossEncoderReranker", FakeCrossEncoderReranker)
    monkeypatch.setattr(service_module, "PromptBuilder", FakePromptBuilder)
    monkeypatch.setattr(service_module, "GroqClient", FakeGroqClient)

    service = service_module.AnswerService("test_repo")
    service.answer("test query")
    received_results = service.prompt_builder.received_results

    assert [
        result.chunk_id
        for result in received_results
    ] == [
        "chunk_2",
        "chunk_1"
    ]

def test_answer_service_sends_prompt_to_llm(monkeypatch):
    monkeypatch.setattr(service_module, "RRFFusion", FakeFusionStrategy)
    monkeypatch.setattr(service_module, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(service_module, "CrossEncoderReranker", FakeCrossEncoderReranker)
    monkeypatch.setattr(service_module, "PromptBuilder", FakePromptBuilder)
    monkeypatch.setattr(service_module, "GroqClient", FakeGroqClient)

    service = service_module.AnswerService("test_repo")
    query = "Explain the login function"
    service.answer(query)

    assert (service.llm.received_prompt == f"PROMPT: {query}")

def test_answer_service_returns_answer_response(monkeypatch):
    monkeypatch.setattr(service_module, "RRFFusion", FakeFusionStrategy)
    monkeypatch.setattr(service_module, "HybridRetriever", FakeHybridRetriever)
    monkeypatch.setattr(service_module, "CrossEncoderReranker", FakeCrossEncoderReranker)
    monkeypatch.setattr(service_module, "PromptBuilder", FakePromptBuilder)
    monkeypatch.setattr(service_module, "GroqClient", FakeGroqClient)

    service = service_module.AnswerService("test_repo")
    response = service.answer("test query")

    assert isinstance(response, AnswerResponse)
    assert (response.answer == "This is the generated answer.")
    assert len(response.sources) == 2
    assert [
        result.chunk_id
        for result in response.sources
    ] == [
        "chunk_2",
        "chunk_1"
    ]