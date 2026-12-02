import json
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer


class EmbeddingManager:

    def __init__(
        self,
        model_name="BAAI/bge-m3",
        batch_size=16
    ):

        self.model_name = model_name
        self.batch_size = batch_size

        self.device = (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Loading embedding model: {model_name}")
        print(f"Device: {self.device}")

        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            local_files_only=True
        )

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        print(f"Embedding dimension: {self.dimension}")

    def load_chunks(self, path):

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data

    def embed_chunks(self, chunks):

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embeddings

    def process_file(self, input_path, output_path=None):

        input_path = Path(input_path)

        data = self.load_chunks(input_path)

        chunks = data["chunks"]

        if not chunks:
            raise ValueError("No chunks found.")

        print(f"\nTotal chunks: {len(chunks)}")

        embeddings = self.embed_chunks(chunks)

        for chunk, embedding in zip(chunks, embeddings):

            chunk["embedding"] = embedding.tolist()

        data["embedding_model"] = self.model_name
        data["embedding_dimension"] = self.dimension

        if output_path is None:

            output_path = (
                input_path.parent / "embedded_chunks.json"
            )

        output_path = Path(output_path)

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False
            )

        print("\n" + "=" * 50)
        print("EMBEDDING COMPLETED")
        print("=" * 50)

        print("Chunks:", len(chunks))
        print("Dimension:", self.dimension)
        print("Output:", output_path)

        return data