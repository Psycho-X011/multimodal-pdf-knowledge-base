import asyncio
import json
import unittest
from types import SimpleNamespace

import numpy as np

from intelligence.retriever import Retriever
from llm.context_builder import ContextBuilder
from llm.rag_pipeline import RAGPipeline
from mcp_server.agent import ToolCallingAgent


def chunk(
    content,
    score,
    document="technical-manual",
    page_start=12,
    page_end=None,
    chunk_id=None
):

    return {
        "score": score,
        "content": content,
        "content_type": "formula" if "formula" in content.lower() else "text",
        "metadata": {
            "document": document,
            "source": "structured_content.json",
            "page_start": page_start,
            "page_end": page_end or page_start,
            "section_path": ["Special cases"]
        },
        "chunk_id": chunk_id or f"chunk-{page_start}-{score}"
    }


class FakeEmbeddingModel:

    def __init__(self):
        self.queries = []

    def encode(self, query, **kwargs):
        self.queries.append(query)
        return np.array([0.1, 0.2, 0.3])


class FakeRetriever:

    def __init__(self, batches, top_k=2):
        self.batches = list(batches)
        self.top_k = top_k
        self.calls = []

    def retrieve(self, embedding, limit=None):
        self.calls.append({"embedding": embedding, "limit": limit})
        return self.batches.pop(0)


class FakeContextBuilder:

    def __init__(self):
        self.calls = []

    def build(self, chunks):
        self.calls.append(chunks)
        return "\n".join(chunk["content"] for chunk in chunks)


class FakePromptBuilder:

    def __init__(self):
        self.calls = []

    def build(self, question, context, grounding_status):
        self.calls.append({
            "question": question,
            "context": context,
            "grounding_status": grounding_status
        })
        return f"PROMPT[{grounding_status}]\n{context}"


class FakeLLM:

    def __init__(self, answer="provider answer"):
        self.answer = answer
        self.prompts = []
        self.chat_calls = 0

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.answer

    def chat_with_tools(self, messages, tools):
        self.chat_calls += 1
        return SimpleNamespace(
            content="direct response",
            tool_calls=[]
        )


class FakeMCPClient:

    def __init__(self, result):
        self.result = result
        self.calls = []

    async def call_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return self.result


def make_pipeline(batches, answer="provider answer"):

    pipeline = object.__new__(RAGPipeline)
    pipeline.embedding_manager = SimpleNamespace(
        model=FakeEmbeddingModel()
    )
    pipeline.retriever = FakeRetriever(batches)
    pipeline.context_builder = FakeContextBuilder()
    pipeline.prompt_builder = FakePromptBuilder()
    pipeline.llm = FakeLLM(answer)
    return pipeline


class GroundedRAGTests(unittest.TestCase):

    def test_retrieval_is_mandatory_when_llm_requests_no_tool(self):

        result = json.dumps({
            "answer": "The PDF answer.",
            "grounding_status": "pdf_supported",
            "sources": [{
                "metadata": {
                    "document": "manual.pdf",
                    "page_start": 4,
                    "page_end": 4
                }
            }]
        })
        agent = object.__new__(ToolCallingAgent)
        agent.llm = FakeLLM()
        agent.mcp_client = FakeMCPClient(result)
        agent.available_tool_names = {"ask_pdf"}
        agent.connected = True

        answer = asyncio.run(agent.ask("What does the document define?"))

        self.assertIn("The PDF answer.", answer)
        self.assertEqual(len(agent.mcp_client.calls), 1)
        self.assertEqual(agent.mcp_client.calls[0][0], "ask_pdf")
        self.assertEqual(agent.llm.chat_calls, 0)

    def test_pdf_formula_and_assumptions_are_preserved(self):

        exact_formula = r"F = k_{\pdf} A / (1 + α T)"
        evidence = chunk(
            "Formula (LaTeX):\n"
            + exact_formula
            + "\nAssumption: T is measured in kelvin."
            + " Boundary condition: T > 0.",
            0.91,
            page_start=27,
            chunk_id="formula-1"
        )
        pipeline = make_pipeline([[evidence]], "PDF answer with exact formula")

        result = pipeline.ask("What is the special formula and its condition?")

        self.assertEqual(result["grounding_status"], "pdf_supported")
        self.assertIn(exact_formula, pipeline.prompt_builder.calls[0]["context"])
        self.assertIn("T is measured in kelvin", pipeline.prompt_builder.calls[0]["context"])
        self.assertIn("T > 0", pipeline.prompt_builder.calls[0]["context"])
        self.assertEqual(result["sources"][0]["metadata"]["page_start"], 27)

    def test_insufficient_evidence_retries_with_larger_pool(self):

        first = chunk("Related but weak text", 0.20, chunk_id="weak")
        second = chunk("Exact PDF evidence", 0.80, chunk_id="strong")
        pipeline = make_pipeline([[first], [second]])

        result = pipeline.ask("Find the exact boundary condition.")

        self.assertTrue(result["retrieval_retry"])
        self.assertEqual(result["retrieval_attempts"], 2)
        self.assertEqual(
            [call["limit"] for call in pipeline.retriever.calls],
            [2, 4]
        )
        self.assertIn("boundary conditions", pipeline.embedding_manager.model.queries[1])
        self.assertEqual(result["grounding_status"], "pdf_supported")

    def test_general_knowledge_fallback_is_explicit(self):

        pipeline = make_pipeline([[], []], "The general answer.")

        result = pipeline.ask("What is a general scientific fact?")

        self.assertEqual(result["grounding_status"], "general_fallback")
        self.assertTrue(result["answer"].startswith("General knowledge fallback:"))
        self.assertEqual(result["sources"], [])

    def test_partial_evidence_is_labeled(self):

        weak = chunk("Only a partial definition is available.", 0.20)
        pipeline = make_pipeline([[weak], []], "Mixed provider response")

        result = pipeline.ask("What is the full definition?")

        self.assertEqual(
            result["grounding_status"],
            "partial_pdf_and_general"
        )
        self.assertTrue(
            result["answer"].startswith(
                "PDF-supported information and clearly labeled general knowledge:"
            )
        )

    def test_context_citations_use_actual_metadata_only(self):

        builder = ContextBuilder()
        context = builder.build([
            chunk("Supported passage", 0.9, "actual-doc", 3, 5),
            {
                "content": "No citation metadata",
                "content_type": "text",
                "metadata": {}
            }
        ])

        self.assertIn("actual-doc, pp. 3-5", context)
        self.assertIn("No verified document citation", context)
        self.assertNotIn("Unknown.pdf", context)

    def test_greeting_does_not_retrieve(self):

        agent = object.__new__(ToolCallingAgent)
        agent.llm = FakeLLM()
        agent.mcp_client = FakeMCPClient("should not be called")
        agent.available_tool_names = {"ask_pdf"}
        agent.connected = True

        answer = asyncio.run(agent.ask("hello"))

        self.assertEqual(answer, "direct response")
        self.assertEqual(agent.mcp_client.calls, [])
        self.assertEqual(agent.llm.chat_calls, 1)

    def test_explicit_non_document_task_does_not_retrieve(self):

        agent = object.__new__(ToolCallingAgent)
        agent.llm = FakeLLM()
        agent.mcp_client = FakeMCPClient("should not be called")
        agent.available_tool_names = {"ask_pdf"}
        agent.connected = True

        answer = asyncio.run(
            agent.ask("write a poem about the sea")
        )

        self.assertEqual(answer, "direct response")
        self.assertEqual(agent.mcp_client.calls, [])
        self.assertEqual(agent.llm.chat_calls, 1)

    def test_existing_mcp_tools_remain_registered(self):

        from mcp_server.server import mcp

        tool_names = {
            tool.name
            for tool in mcp._tool_manager.list_tools()
        }

        self.assertTrue({
            "ask_pdf",
            "search_documents",
            "list_documents",
            "get_document_info"
        }.issubset(tool_names))


if __name__ == "__main__":
    unittest.main()
