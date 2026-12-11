from models.retrieval_result import RetrievalResult

class PromptBuilder:
    def _build_context(self, results: list[RetrievalResult]) -> str:
        sections = []
        for result in results:
            sections.append(
                f"""
==================================================

File:
{result.file_path}

Function:
{result.function_name}

Lines:
{result.start_line}-{result.end_line}

Code:

{result.code_text}
"""
            )

        return "\n".join(sections)

    def build_prompt(self, query: str, results: list[RetrievalResult]) -> str:
        context = self._build_context(results)

        return f"""
You are CodeInsight AI, an expert software engineer.

Answer the user's question ONLY using the provided repository context.

If the repository does not contain enough information,
say so instead of guessing.

Repository Context:

{context}

User Question:

{query}

Instructions:

1. Base your answer only on the repository context.
2. Mention filenames whenever relevant.
3. Explain your reasoning clearly.
4. Do not hallucinate APIs or functions.
5. If multiple files contribute to the answer, explain how they interact.
"""