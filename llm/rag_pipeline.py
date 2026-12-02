from intelligence.embedding_manager import EmbeddingManager
from intelligence.retriever import Retriever

from llm.context_builder import ContextBuilder
from llm.prompt_builder import PromptBuilder
from llm.llm_factory import create_llm_provider

from vector_store.qdrant_manager import QdrantManager

class RAGPipeline:

    def __init__(self, top_k=5, provider_env="ANALYSIS_LLM_PROVIDER"):

        print("Initializing RAG Pipeline...")

        self.embedding_manager = EmbeddingManager(
            model_name="BAAI/bge-m3"
        )

        self.qdrant = QdrantManager(
            storage_path="data/vector_db",
            collection_name="pdf_knowledge_base",
            vector_size=self.embedding_manager.dimension
        )

        self.retriever = Retriever(
            qdrant_manager=self.qdrant,
            top_k=top_k
        )

        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder()

        self.llm = create_llm_provider(
            provider_env=provider_env
        )

        print("RAG Pipeline initialized successfully.")

    def ask(self, question):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        print("\nGenerating query embedding...")

        query_embedding = self.embedding_manager.model.encode(
            question,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).tolist()

        print("Retrieving relevant chunks...")

        retrieved_chunks = self.retriever.retrieve(
            query_embedding
        )

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": "No relevant information was found.",
                "sources": []
            }

        print("Building context...")

        context = self.context_builder.build(
            retrieved_chunks
        )

        prompt = self.prompt_builder.build(
            question=question,
            context=context
        )

        print("Generating answer with LLM...")

        answer = self.llm.generate(prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "score": chunk["score"],
                    "metadata": chunk["metadata"],
                    "chunk_id": chunk["chunk_id"]
                }
                for chunk in retrieved_chunks
            ]
        }

    def close(self):
        self.qdrant.close()
        self.llm.close()