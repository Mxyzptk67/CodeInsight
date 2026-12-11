from fusion.rrf import RRFFusion
from retrieval.hybrid import HybridRetriever
from reranker.cross_encoder import CrossEncoderReranker
from llm.prompt_builder import PromptBuilder
from llm.groq_client import GroqClient
from models.answer_response import AnswerResponse

class AnswerService:
    def __init__(self, repo_slug: str):
        self.retriever = HybridRetriever(repo_slug, RRFFusion())
        self.reranker = CrossEncoderReranker()
        self.prompt_builder = PromptBuilder()
        self.llm = GroqClient()

    def answer(self, query: str) -> AnswerResponse:
        retrieved_results = (self.retriever.retrieve(query))
        reranked_results = (self.reranker.rerank(query,retrieved_results))
        prompt = (self.prompt_builder.build_prompt(query,reranked_results))
        answer = (self.llm.generate(prompt))

        return AnswerResponse(answer=answer,sources=reranked_results)