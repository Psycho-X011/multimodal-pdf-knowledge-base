from pathlib import Path
import uuid

from qdrant_client import QdrantClient, models

class QdrantManager:

    def __init__(
        self,
        storage_path="data/vector_db",
        collection_name="pdf_knowledge_base",
        vector_size=1024
    ):

        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.collection_name = collection_name
        self.vector_size = vector_size

        self.client = None
        try:
            self.client = QdrantClient(
                path=str(self.storage_path),
                # Qdrant's local backend probes SQLite thread safety with a
                # ``with sqlite3.connect(':memory:')`` block that does not
                # close the connection on Python 3.13. The explicit flag
                # avoids that leaking probe; lifecycle remains owned by
                # ``close`` below.
                force_disable_check_same_thread=True,
            )
            self._create_collection()
        except BaseException:
            # Local Qdrant owns a SQLite connection. Construction can fail
            # while inspecting or creating the collection, including on
            # cancellation, so close a partially-created client.
            client = self.client
            self.client = None
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    # ==================================================
    # CREATE COLLECTION
    # ==================================================

    def _create_collection(self):

        collections = self.client.get_collections().collections

        exists = any(
            collection.name == self.collection_name
            for collection in collections
        )

        if not exists:

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE
                )
            )

            print(
                f"Collection created: {self.collection_name}"
            )

        else:

            info = self.client.get_collection(
                self.collection_name
            )

            existing_size = info.config.params.vectors.size

            if existing_size != self.vector_size:

                raise ValueError(
                    f"Vector dimension mismatch. "
                    f"Expected {self.vector_size}, "
                    f"found {existing_size}."
                )

            print(
                f"Collection already exists: {self.collection_name}"
            )

    # ==================================================
    # GENERATE POINT ID
    # ==================================================

    @staticmethod
    def _generate_point_id(chunk):

        chunk_id = chunk.get("chunk_id")

        if not chunk_id:

            raise ValueError(
                "Every chunk must have a unique chunk_id."
            )

        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"pdf-rag:{chunk_id}"
            )
        )

    # ==================================================
    # VALIDATE DOCUMENT CHUNKS
    # ==================================================

    @staticmethod
    def _validate_chunks(chunks):

        seen_ids = set()

        for chunk in chunks:

            chunk_id = chunk.get("chunk_id")

            if not chunk_id:

                raise ValueError(
                    "A chunk is missing its chunk_id."
                )

            if chunk_id in seen_ids:

                raise ValueError(
                    f"Duplicate chunk_id detected: {chunk_id}"
                )

            seen_ids.add(chunk_id)

            metadata = chunk.get("metadata")

            if not isinstance(metadata, dict):

                raise ValueError(
                    f"Invalid metadata for chunk: {chunk_id}"
                )

            document_name = metadata.get("document")

            if not document_name:

                raise ValueError(
                    f"Missing document name in chunk: {chunk_id}"
                )

        return True

    # ==================================================
    # BUILD DOCUMENT FILTER
    # ==================================================

    @staticmethod
    def _document_filter(document_name):

        if not document_name:

            raise ValueError(
                "Document name cannot be empty."
            )

        return models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.document",
                    match=models.MatchValue(
                        value=document_name
                    )
                )
            ]
        )

    # ==================================================
    # UPSERT CHUNKS
    # ==================================================

    def upsert_chunks(self, chunks, embeddings):

        if len(chunks) != len(embeddings):

            raise ValueError(
                "Chunks and embeddings count do not match."
            )

        if not chunks:

            return 0

        self._validate_chunks(chunks)

        points = []

        for chunk, embedding in zip(chunks, embeddings):

            if len(embedding) != self.vector_size:

                raise ValueError(
                    f"Invalid embedding dimension. "
                    f"Expected {self.vector_size}, "
                    f"got {len(embedding)}."
                )

            payload = dict(chunk)

            # Embeddings are stored as vectors,
            # not duplicated inside the payload.
            payload.pop("embedding", None)

            points.append(
                models.PointStruct(
                    id=self._generate_point_id(chunk),
                    vector=embedding,
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True
        )

        print(
            f"Successfully stored {len(points)} chunks in Qdrant."
        )

        return len(points)

    # ==================================================
    # SEARCH
    # ==================================================

    def search(self, query_embedding, limit=5):

        if limit < 1:

            raise ValueError(
                "Search limit must be greater than zero."
            )

        if len(query_embedding) != self.vector_size:

            raise ValueError(
                "Query embedding has an incompatible dimension."
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
            with_vectors=False
        )

        return [
            {
                "score": point.score,
                "payload": point.payload
            }
            for point in results.points
        ]

    # ==================================================
    # SEARCH WITH DOCUMENT FILTER
    # ==================================================

    def search_document(
        self,
        query_embedding,
        document_name,
        limit=5
    ):

        if limit < 1:

            raise ValueError(
                "Search limit must be greater than zero."
            )

        if len(query_embedding) != self.vector_size:

            raise ValueError(
                "Query embedding has an incompatible dimension."
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=self._document_filter(
                document_name
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False
        )

        return [
            {
                "score": point.score,
                "payload": point.payload
            }
            for point in results.points
        ]

    # ==================================================
    # GET DOCUMENT CHUNK IDS
    # ==================================================

    def get_document_chunk_ids(self, document_name):

        document_filter = self._document_filter(
            document_name
        )

        chunk_ids = set()
        offset = None

        while True:

            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=document_filter,
                limit=256,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False
            )

            for point in points:

                if point.payload:

                    chunk_id = point.payload.get("chunk_id")

                    if chunk_id:

                        chunk_ids.add(chunk_id)

            if next_offset is None:

                break

            offset = next_offset

        return chunk_ids

    def get_document_point_records(self, document_name):
        """Return point IDs and chunk IDs for consistency verification."""

        document_filter = self._document_filter(document_name)
        records = []
        offset = None

        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=document_filter,
                limit=256,
                offset=offset,
                with_payload=["chunk_id", "content_type", "metadata"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                records.append({
                    "point_id": str(point.id),
                    "chunk_id": payload.get("chunk_id"),
                    "content_type": payload.get("content_type"),
                })
            if next_offset is None:
                break
            offset = next_offset

        return records

    def iter_payloads(self, limit=1000):
        """Return a bounded local payload snapshot for lexical retrieval."""

        payloads = []
        offset = None
        while len(payloads) < limit:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=min(256, limit - len(payloads)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            payloads.extend(point.payload or {} for point in points)
            if next_offset is None:
                break
            offset = next_offset
        return payloads

    def list_document_names(self):
        """List document identifiers present in the collection."""

        names = set()
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["metadata"],
                with_vectors=False,
            )
            for point in points:
                metadata = (point.payload or {}).get("metadata") or {}
                if metadata.get("document"):
                    names.add(metadata["document"])
            if next_offset is None:
                break
            offset = next_offset
        return sorted(names)

    def verify_document_index(self, document_name, expected_chunk_ids):
        """Return a non-destructive consistency report for one document."""

        expected = set(expected_chunk_ids)
        actual = self.get_document_chunk_ids(document_name)
        duplicates = len(self.get_document_point_records(document_name)) - len(actual)
        return {
            "document": document_name,
            "expected_count": len(expected),
            "actual_count": len(actual),
            "missing_chunk_ids": sorted(expected - actual),
            "stale_chunk_ids": sorted(actual - expected),
            "duplicate_chunk_count": max(duplicates, 0),
            "consistent": expected == actual and duplicates == 0,
        }

    # ==================================================
    # CHECK DOCUMENT INDEX
    # ==================================================

    def is_document_indexed(
        self,
        document_name,
        expected_chunk_ids
    ):

        expected_chunk_ids = set(
            expected_chunk_ids
        )

        if not expected_chunk_ids:

            return False

        existing_chunk_ids = (
            self.get_document_chunk_ids(document_name)
        )

        return existing_chunk_ids == expected_chunk_ids

    # ==================================================
    # DELETE STALE DOCUMENT CHUNKS
    # ==================================================

    def delete_stale_document_chunks(
        self,
        document_name,
        keep_chunk_ids
    ):

        keep_chunk_ids = set(
            keep_chunk_ids
        )

        document_filter = self._document_filter(
            document_name
        )

        stale_point_ids = []
        offset = None

        while True:

            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=document_filter,
                limit=256,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False
            )

            for point in points:

                chunk_id = None

                if point.payload:

                    chunk_id = point.payload.get("chunk_id")

                if chunk_id not in keep_chunk_ids:

                    stale_point_ids.append(
                        point.id
                    )

            if next_offset is None:

                break

            offset = next_offset

        if stale_point_ids:

            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=stale_point_ids
                ),
                wait=True
            )

        print(
            f"Removed {len(stale_point_ids)} stale vectors "
            f"from {document_name}."
        )

        return len(stale_point_ids)

    # ==================================================
    # DELETE COMPLETE DOCUMENT
    # ==================================================

    def delete_document(self, document_name):

        document_filter = self._document_filter(
            document_name
        )

        existing_count = self.client.count(
            collection_name=self.collection_name,
            count_filter=document_filter,
            exact=True
        ).count

        if existing_count == 0:

            print(
                f"No vectors found for document: {document_name}"
            )

            return 0

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=document_filter
            ),
            wait=True
        )

        print(
            f"Deleted {existing_count} vectors "
            f"from {document_name}."
        )

        return existing_count

    # ==================================================
    # COLLECTION COUNT
    # ==================================================

    def count(self):

        return self.client.count(
            collection_name=self.collection_name,
            exact=True
        ).count

    # ==================================================
    # DOCUMENT COUNT
    # ==================================================

    def count_document(self, document_name):

        return self.client.count(
            collection_name=self.collection_name,
            count_filter=self._document_filter(
                document_name
            ),
            exact=True
        ).count

    # ==================================================
    # COLLECTION INFORMATION
    # ==================================================

    def get_collection_info(self):

        info = self.client.get_collection(
            collection_name=self.collection_name
        )

        return {
            "collection_name": self.collection_name,
            "vector_size": self.vector_size,
            "distance": str(
                info.config.params.vectors.distance
            ),
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count
        }

    # ==================================================
    # CLOSE
    # ==================================================

    def close(self):
        client = self.client
        self.client = None
        if client is not None:
            try:
                client.close()
            finally:
                self.client = None

    def __del__(self):
        # Best-effort safety net for callers that do not use the context
        # manager. Explicit close remains the preferred lifecycle boundary.
        try:
            self.close()
        except Exception:
            pass
