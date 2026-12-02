from vector_store.qdrant_manager import QdrantManager


class Retriever:

    def __init__(
        self,
        qdrant_manager=None,
        top_k=5
    ):
        self.qdrant = qdrant_manager or QdrantManager()
        self.top_k = top_k

    def retrieve(self, query_embedding):

        if not query_embedding:
            raise ValueError("Query embedding cannot be empty.")

        results = self.qdrant.search(
            query_embedding=query_embedding,
            limit=self.top_k
        )

        retrieved_chunks = []

        for result in results:

            payload = result["payload"]

            retrieved_chunks.append({
                "score": result["score"],
                "content": payload.get("content", ""),
                "content_type": payload.get("content_type", "text"),
                "metadata": payload.get("metadata", {}),
                "chunk_id": payload.get("chunk_id")
            })

        return retrieved_chunks

    def close(self):
        self.qdrant.close()