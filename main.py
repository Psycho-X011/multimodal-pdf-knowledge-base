from dotenv import load_dotenv
load_dotenv()

import json
import traceback
from pathlib import Path
from datetime import datetime, timezone

from preprocessing.pdf_scanner import PDFScanner
from preprocessing.pdf_processor import PDFProcessor
from processing.chunker import ContentChunker
from intelligence.embedding_manager import EmbeddingManager
from vector_store.qdrant_manager import QdrantManager


# ======================================================
# CONFIGURATION
# ======================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "pdf"
VECTOR_DB_DIR = PROJECT_ROOT / "data" / "vector_db"

ERROR_REPORT_FILE = PROJECT_ROOT / "data" / "processed" / "pipeline_errors.json"

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIMENSION = 1024
BATCH_SIZE = 16

CHUNK_SIZE = 500
CHUNK_OVERLAP = 0

COLLECTION_NAME = "pdf_knowledge_base"


# ======================================================
# PDF PIPELINE
# ======================================================

class PDFPipeline:

    def __init__(self):

        print("\n" + "=" * 70)
        print("INITIALIZING PDF KNOWLEDGE BASE PIPELINE")
        print("=" * 70)

        self.scanner = PDFScanner(
            raw_dir=str(RAW_DIR)
        )

        self.processor = PDFProcessor(
            raw_dir=str(RAW_DIR),
            processed_dir=str(PROCESSED_DIR),
            tier="standard"
        )

        self.chunker = ContentChunker(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        self.embedding_manager = None
        self.qdrant = None

        self.stats = {
            "total": 0,
            "successful": 0,
            "completed": 0,
            "skipped": 0,
            "failed": 0,
            "failed_documents": [],
            "chunks": 0,
            "embedded": 0,
            "stored": 0,
            "stale_deleted": 0,
            "fully_skipped": 0
        }

    # ==================================================
    # JSON HELPERS
    # ==================================================

    @staticmethod
    def load_json(path):

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def save_json(path, data):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4
            )

        temporary_path.replace(path)

    # ==================================================
    # ERROR REPORT
    # ==================================================

    def save_error_report(self):

        report = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "total_documents": self.stats["total"],
            "successful_documents": self.stats["successful"],
            "failed_documents": self.stats["failed"],
            "errors": self.stats["failed_documents"]
        }

        self.save_json(
            ERROR_REPORT_FILE,
            report
        )

    # ==================================================
    # MANAGERS
    # ==================================================

    def get_embedding_manager(self):

        if self.embedding_manager is None:

            self.embedding_manager = EmbeddingManager(
                model_name=EMBEDDING_MODEL,
                batch_size=BATCH_SIZE
            )

        return self.embedding_manager

    def get_qdrant(self, vector_size):

        if self.qdrant is None:

            self.qdrant = QdrantManager(
                storage_path=str(VECTOR_DB_DIR),
                collection_name=COLLECTION_NAME,
                vector_size=vector_size
            )

        elif self.qdrant.vector_size != vector_size:

            raise ValueError(
                "Qdrant vector dimension mismatch."
            )

        return self.qdrant

    # ==================================================
    # PIPELINE MANIFEST
    # ==================================================

    @staticmethod
    def get_pipeline_config():

        return {
            "chunker": {
                "version": "2",
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP
            },
            "embedding": {
                "model": EMBEDDING_MODEL,
                "dimension": EMBEDDING_DIMENSION
            }
        }

    def load_pipeline_manifest(self, path):

        if not path.exists():
            return {}

        try:
            return self.load_json(path)

        except (json.JSONDecodeError, OSError):

            print("Warning: Pipeline manifest is invalid.")
            return {}

    # ==================================================
    # PROCESS DOCUMENT
    # ==================================================

    def process_document(self, pdf_path):

        pdf_path = Path(pdf_path)

        document_name = pdf_path.stem

        print("\n" + "=" * 70)
        print(f"PROCESSING DOCUMENT: {pdf_path.name}")
        print("=" * 70)

        # --------------------------------------------------
        # STEP 1: PDF PROCESSING
        # --------------------------------------------------

        result = self.processor.process(pdf_path)

        status = result["status"]
        output_dir = Path(result["output_dir"])

        if status not in ("completed", "skipped"):

            raise ValueError(
                f"Unexpected processing status: {status}"
            )

        # --------------------------------------------------
        # STEP 2: READ SOURCE MANIFEST
        # --------------------------------------------------

        source_manifest_file = (
            output_dir / "processing_manifest.json"
        )

        if not source_manifest_file.exists():

            raise FileNotFoundError(
                "processing_manifest.json not found."
            )

        source_manifest = self.load_json(
            source_manifest_file
        )

        source_hash = source_manifest.get("sha256")

        if not source_hash:

            raise ValueError(
                "SHA-256 hash missing from processing manifest."
            )

        # --------------------------------------------------
        # STEP 3: PIPELINE MANIFEST
        # --------------------------------------------------

        pipeline_manifest_file = (
            output_dir / "pipeline_manifest.json"
        )

        old_manifest = self.load_pipeline_manifest(
            pipeline_manifest_file
        )

        current_config = self.get_pipeline_config()

        source_unchanged = (
            old_manifest.get("source_sha256") == source_hash
        )

        config_unchanged = (
            old_manifest.get("config") == current_config
        )

        # --------------------------------------------------
        # STEP 4: CHECK EXISTING ARTIFACTS
        # --------------------------------------------------

        structured_file = (
            output_dir / "structured_content.json"
        )

        chunks_file = (
            output_dir / "chunks.json"
        )

        embedded_file = (
            output_dir / "embedded_chunks.json"
        )

        if not structured_file.exists():

            raise FileNotFoundError(
                f"Structured content not found: {structured_file}"
            )

        chunks_are_valid = (
            source_unchanged
            and config_unchanged
            and chunks_file.exists()
        )

        embedded_are_valid = (
            chunks_are_valid
            and embedded_file.exists()
            and old_manifest.get("embedding_model") == EMBEDDING_MODEL
            and old_manifest.get("embedding_dimension") == EMBEDDING_DIMENSION
        )

        # --------------------------------------------------
        # STEP 5: CHUNKING
        # --------------------------------------------------

        if chunks_are_valid:

            print("\n[1/5] Chunking skipped.")

            chunk_data = self.load_json(
                chunks_file
            )

        else:

            print("\n[1/5] Regenerating chunks...")

            chunk_data = self.chunker.process(
                structured_file,
                chunks_file
            )

        chunks = chunk_data.get("chunks", [])

        if not chunks:

            raise ValueError(
                "No chunks generated."
            )

        self.stats["chunks"] += len(chunks)

        print(f"Total chunks: {len(chunks)}")

        # --------------------------------------------------
        # STEP 6: EMBEDDINGS
        # --------------------------------------------------

        if embedded_are_valid:

            print("\n[2/5] Embedding skipped.")

            embedded_data = self.load_json(
                embedded_file
            )

        else:

            print("\n[2/5] Generating embeddings...")

            embedding_manager = self.get_embedding_manager()

            embedded_data = embedding_manager.process_file(
                chunks_file,
                embedded_file
            )

        embedded_chunks = embedded_data.get(
            "chunks", []
        )

        if not embedded_chunks:

            raise ValueError(
                "No embedded chunks found."
            )

        if embedded_data.get("embedding_model") != EMBEDDING_MODEL:

            raise ValueError(
                "Embedding model mismatch."
            )

        embedding_dimension = embedded_data.get(
            "embedding_dimension"
        )

        if embedding_dimension != EMBEDDING_DIMENSION:

            raise ValueError(
                "Embedding dimension mismatch."
            )

        # Validate chunk IDs and vectors.

        chunk_ids = []
        embeddings = []

        for chunk in embedded_chunks:

            chunk_id = chunk.get("chunk_id")
            embedding = chunk.get("embedding")

            if not chunk_id or embedding is None:

                raise ValueError(
                    "Chunk is missing its ID or embedding."
                )

            if len(embedding) != EMBEDDING_DIMENSION:

                raise ValueError(
                    "Invalid embedding dimension."
                )

            chunk_ids.append(chunk_id)
            embeddings.append(embedding)

        if len(set(chunk_ids)) != len(chunk_ids):

            raise ValueError(
                "Duplicate chunk IDs detected."
            )

        if len(embedded_chunks) != len(chunks):

            raise ValueError(
                "Chunk count and embedded chunk count mismatch."
            )

        self.stats["embedded"] += len(embeddings)

        print(f"Embedded chunks: {len(embeddings)}")

        # --------------------------------------------------
        # STEP 7: CHECK QDRANT
        # --------------------------------------------------

        print("\n[3/5] Checking Qdrant...")

        qdrant = self.get_qdrant(
            vector_size=EMBEDDING_DIMENSION
        )

        existing_chunk_ids = qdrant.get_document_chunk_ids(
            document_name=document_name
        )

        expected_chunk_ids = set(chunk_ids)

        qdrant_is_valid = (
            existing_chunk_ids == expected_chunk_ids
        )

        pipeline_is_valid = (
            source_unchanged
            and config_unchanged
            and embedded_are_valid
        )

        # --------------------------------------------------
        # STEP 8: INCREMENTAL INDEXING
        # --------------------------------------------------

        if pipeline_is_valid and qdrant_is_valid:

            print("\n[4/5] Qdrant indexing skipped.")
            print("Document is already fully indexed.")

            self.stats["fully_skipped"] += 1

        else:

            print("\n[4/5] Updating Qdrant...")

            qdrant.upsert_chunks(
                chunks=embedded_chunks,
                embeddings=embeddings
            )

            self.stats["stored"] += len(embedded_chunks)

            deleted = qdrant.delete_stale_document_chunks(
                document_name=document_name,
                keep_chunk_ids=chunk_ids
            )

            self.stats["stale_deleted"] += deleted

        # --------------------------------------------------
        # STEP 9: SAVE PIPELINE MANIFEST
        # --------------------------------------------------

        print("\n[5/5] Saving pipeline manifest...")

        manifest = {
            "document": document_name,
            "source_file": pdf_path.name,
            "source_sha256": source_hash,
            "config": current_config,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "chunk_count": len(chunks),
            "chunk_ids": chunk_ids,
            "indexed": True,
            "indexed_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        self.save_json(
            pipeline_manifest_file,
            manifest
        )

        if status == "completed":
            self.stats["completed"] += 1

        elif status == "skipped":
            self.stats["skipped"] += 1

        print("\nDOCUMENT COMPLETED")
        print("-" * 60)

        print(f"Document: {document_name}")
        print(f"Chunks: {len(chunks)}")
        print(f"Embeddings: {len(embeddings)}")

        final_count = qdrant.count_document(
            document_name=document_name
        )

        print(f"Qdrant vectors: {final_count}")

        print("-" * 60)

    # ==================================================
    # RUN PIPELINE
    # ==================================================

    def run(self):

        print("\nScanning raw PDF directory...")

        pdf_files = self.scanner.scan()

        self.stats["total"] = len(pdf_files)

        if not pdf_files:

            print("No PDF files found.")
            self.save_error_report()
            return

        print(f"\nFound {len(pdf_files)} PDF files.")

        for index, pdf_path in enumerate(
            pdf_files,
            start=1
        ):

            print(
                f"\n\nDOCUMENT {index}/{len(pdf_files)}"
            )

            try:

                self.process_document(pdf_path)

                self.stats["successful"] += 1

            except Exception as error:

                self.stats["failed"] += 1

                error_record = {
                    "file": Path(pdf_path).name,
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "time": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "traceback": traceback.format_exc()
                }

                self.stats["failed_documents"].append(
                    error_record
                )

                print("\nDOCUMENT PROCESSING FAILED")
                print("-" * 60)

                print(f"File: {pdf_path}")
                print(f"Error: {error}")

                traceback.print_exc()

                print("-" * 60)

        self.save_error_report()

        self.print_summary()

    # ==================================================
    # SUMMARY
    # ==================================================

    def print_summary(self):

        print("\n\n")
        print("=" * 70)
        print("PDF PIPELINE SUMMARY")
        print("=" * 70)

        print(f"Total PDFs: {self.stats['total']}")
        print(f"Successful: {self.stats['successful']}")
        print(f"Completed: {self.stats['completed']}")
        print(f"Skipped by PDF processor: {self.stats['skipped']}")
        print(f"Failed: {self.stats['failed']}")

        print("-" * 70)

        print(f"Total chunks: {self.stats['chunks']}")
        print(f"Embedded chunks: {self.stats['embedded']}")
        print(f"Stored vectors: {self.stats['stored']}")
        print(f"Stale vectors deleted: {self.stats['stale_deleted']}")
        print(f"Fully skipped documents: {self.stats['fully_skipped']}")

        if self.qdrant is not None:

            print("-" * 70)

            print(
                f"Total Qdrant points: {self.qdrant.count()}"
            )

        print("-" * 70)

        print(f"Error report: {ERROR_REPORT_FILE}")

        print("=" * 70)

        if self.stats["failed"] == 0:

            print("PIPELINE FINISHED SUCCESSFULLY")

        else:

            print("PIPELINE FINISHED WITH ERRORS")

        print("=" * 70)

    # ==================================================
    # CLOSE
    # ==================================================

    def close(self):

        if self.qdrant is not None:

            self.qdrant.close()
            self.qdrant = None


# ======================================================
# MAIN
# ======================================================

def main():

    pipeline = PDFPipeline()

    try:

        pipeline.run()

    except KeyboardInterrupt:

        print("\nPipeline interrupted.")

    except Exception as error:

        print(f"\nFATAL ERROR: {error}")
        traceback.print_exc()

    finally:

        pipeline.close()


if __name__ == "__main__":

    main()