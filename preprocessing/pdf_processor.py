from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import hashlib
import json
import shutil
import stat
import subprocess
import sys
import uuid

from processing.table_processor import TableProcessor
from intelligence.table_analyzer import TableAnalyzer
from processing.table_serializer import TableSerializer


class PDFProcessor:

    def __init__(
        self,
        raw_dir="data/raw",
        processed_dir="data/processed/pdf",
        tier="standard",
        timeout=7200
    ):

        self.raw_dir = Path(raw_dir).resolve()
        self.processed_dir = Path(processed_dir).resolve()

        self.tier = tier
        self.timeout = timeout

        self.mineru_command = shutil.which("mineru-kit")
        if self.mineru_command is None:
            local_command = Path(sys.executable).with_name("mineru-kit")
            if local_command.is_file():
                self.mineru_command = str(local_command)

        if not self.mineru_command:
            raise RuntimeError(
                "MinerU CLI not found. "
                "Make sure mineru-kit is installed "
                "inside your active virtual environment."
            )

        if self.tier not in {
            "flash", "basic", "standard", "advanced"
        }:
            raise ValueError("Invalid MinerU tier.")

        self.processed_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # ---------------------------------
    # Calculate PDF hash
    # ---------------------------------

    @staticmethod
    def calculate_hash(file_path):

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                sha256.update(chunk)

        return sha256.hexdigest()

    # ---------------------------------
    # Create output directory
    # ---------------------------------

    def get_output_dir(self, pdf_path):

        relative_path = pdf_path.resolve().relative_to(
            self.raw_dir
        )

        return (
            self.processed_dir
            / relative_path.parent
            / relative_path.stem
        )

    # ---------------------------------
    # Check previous processing
    # ---------------------------------

    def is_processed(self, output_dir, pdf_hash):

        manifest_path = (
            output_dir / "processing_manifest.json"
        )

        required_files = [
            "markdown.md",
            "middle_json.json",
            "structured_content.json"
        ]

        if not manifest_path.exists():
            return False

        for filename in required_files:

            if not (output_dir / filename).is_file():
                return False

        try:

            manifest = json.loads(
                manifest_path.read_text(
                    encoding="utf-8"
                )
            )

            return (
                manifest.get("status") == "completed"
                and manifest.get("sha256") == pdf_hash
                and manifest.get("tier") == self.tier
            )

        except (OSError, json.JSONDecodeError):

            return False

    # ---------------------------------
    # Safely extract ZIP
    # ---------------------------------

    @staticmethod
    def extract_zip(zip_path, destination):

        destination = destination.resolve()

        with ZipFile(zip_path, "r") as archive:

            for member in archive.infolist():

                normalized_name = member.filename.replace(
                    "\\", "/"
                )

                member_path = PurePosixPath(
                    normalized_name
                )

                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or (
                        member_path.parts
                        and ":" in member_path.parts[0]
                    )
                ):

                    raise ValueError(
                        f"Unsafe ZIP entry: {member.filename}"
                    )

                target = (
                    destination.joinpath(
                        *member_path.parts
                    )
                ).resolve()

                if (
                    target != destination
                    and destination not in target.parents
                ):

                    raise ValueError(
                        f"Unsafe ZIP destination: {member.filename}"
                    )

                if member.is_dir():

                    target.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    continue

                mode = member.external_attr >> 16

                if stat.S_ISLNK(mode):

                    raise ValueError(
                        f"ZIP symlink is not allowed: {member.filename}"
                    )

                target.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                with archive.open(member) as source:

                    with open(target, "wb") as output:

                        shutil.copyfileobj(
                            source,
                            output
                        )

    # ---------------------------------
    # Find document root in ZIP
    # ---------------------------------

    @staticmethod
    def find_document_root(extracted_dir):

        markdown_files = sorted(
            extracted_dir.rglob("markdown.md")
        )

        if not markdown_files:

            raise RuntimeError(
                "MinerU ZIP does not contain markdown.md"
            )

        if len(markdown_files) > 1:

            raise RuntimeError(
                "Multiple markdown.md files found in ZIP."
            )

        document_root = markdown_files[0].parent

        required_files = [
            "middle_json.json",
            "structured_content.json"
        ]

        for filename in required_files:

            if not (
                document_root / filename
            ).is_file():

                raise RuntimeError(
                    f"MinerU output missing: {filename}"
                )

        return document_root

    # ---------------------------------
    # Run MinerU
    # ---------------------------------

    @staticmethod
    def format_page_range(page_range):
        """Format a one-based inclusive page range for MinerU's CLI."""

        if page_range is None:
            return "all"
        if len(page_range) != 2 or page_range[0] < 1 or page_range[1] < page_range[0]:
            raise ValueError("page_range must be a one-based inclusive (start, end) tuple")
        return f"{page_range[0]}-{page_range[1]}"

    def run_mineru(self, pdf_path, zip_path, *, page_range=None):

        command = [
            self.mineru_command,
            "parse",
            str(pdf_path.resolve()),
            "-o",
            str(zip_path.resolve()),
            "--format",
            "zip",
            "--tier",
            self.tier,
            "--ocr-mode",
            "auto",
        ]
        if page_range is not None:
            command.extend(["--pages", self.format_page_range(page_range)])

        print("\nRunning MinerU...")
        print(f"Tier: {self.tier}")

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False
        )

        if result.returncode != 0:

            raise RuntimeError(
                "MinerU processing failed:\n"
                + result.stderr[-5000:]
            )

        if not zip_path.is_file():

            raise RuntimeError(
                "MinerU finished without generating ZIP output."
            )

        return result

    def extract_mineru(self, pdf_path, output_dir, *, page_range=None):
        """Run MinerU into an explicitly supplied directory.

        This is the adapter-facing path.  The normal ``process`` path below
        retains its existing production output and caching behavior.
        """

        pdf_path = Path(pdf_path).resolve()
        output_dir = Path(output_dir).resolve()

        if not pdf_path.is_file():
            raise FileNotFoundError(pdf_path)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"MinerU adapter output is not empty: {output_dir}")

        with TemporaryDirectory(prefix="mineru_adapter_") as temp_dir:
            temp_dir = Path(temp_dir)
            zip_path = temp_dir / "result.zip"
            extracted_dir = temp_dir / "extracted"
            extracted_dir.mkdir()

            self.run_mineru(pdf_path, zip_path, page_range=page_range)
            self.extract_zip(zip_path, extracted_dir)
            document_root = self.find_document_root(extracted_dir)

            output_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(document_root, output_dir, dirs_exist_ok=True)

        return output_dir

    # ---------------------------------
    # Install results
    # ---------------------------------

    @staticmethod
    def install_results(source_dir, output_dir):

        output_dir.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        staging_dir = output_dir.parent / (
            f".{output_dir.name}.tmp-{uuid.uuid4().hex}"
        )

        backup_dir = output_dir.parent / (
            f".{output_dir.name}.backup-{uuid.uuid4().hex}"
        )

        shutil.copytree(
            source_dir,
            staging_dir
        )

        try:

            if output_dir.exists():

                output_dir.rename(backup_dir)

            staging_dir.rename(output_dir)

            if backup_dir.exists():

                shutil.rmtree(backup_dir)

        except Exception:

            if output_dir.exists() and backup_dir.exists():

                shutil.rmtree(output_dir)

            if backup_dir.exists():

                backup_dir.rename(output_dir)

            raise

        finally:

            if staging_dir.exists():

                shutil.rmtree(staging_dir)

    # ---------------------------------
    # Process tables
    # ---------------------------------

    @staticmethod
    def process_tables(document_dir, source_name):

        document_dir = Path(document_dir)

        middle_json_path = (
            document_dir / "middle_json.json"
        )

        if not middle_json_path.is_file():

            raise FileNotFoundError(
                f"middle_json.json not found: {middle_json_path}"
            )

        with open(
            middle_json_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        processor = TableProcessor()
        analyzer = TableAnalyzer()
        serializer = TableSerializer()

        output_dir = document_dir / "tables"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        table_index = 0

        for page in data.get("pages", []):

            for block in page.get("blocks", []):

                if block.get("type") != "table":
                    continue

                content_items = block.get("content", [])

                if not isinstance(content_items, list):
                    continue

                for item in content_items:

                    if not isinstance(item, dict):
                        continue

                    html = item.get("content", "")

                    table = processor.process_table(html)

                    if not table.get("matrix"):
                        continue

                    analysis = analyzer.analyze(table)

                    serialized = serializer.serialize(
                        table=table,
                        analysis=analysis,
                        page_number=page.get("page_idx"),
                        table_index=table_index,
                        source=source_name
                    )

                    output_path = (
                        output_dir / f"table_{table_index}.json"
                    )

                    serializer.save(
                        serialized,
                        output_path
                    )

                    print(
                        f"Table {table_index}: "
                        f"page {page.get('page_idx')}, "
                        f"{table['row_count']} rows x "
                        f"{table['column_count']} columns"
                    )

                    table_index += 1

        # Remove outdated table files

        for old_file in output_dir.glob("table_*.json"):

            try:

                old_index = int(
                    old_file.stem.split("_")[-1]
                )

            except ValueError:
                continue

            if old_index >= table_index:
                old_file.unlink()

        print(f"Tables saved: {table_index}")

        return table_index

    # ---------------------------------
    # Main processing function
    # ---------------------------------

    def process(self, pdf_path):

        pdf_path = Path(pdf_path).resolve()

        if not pdf_path.is_file():

            raise FileNotFoundError(pdf_path)

        if pdf_path.suffix.lower() != ".pdf":

            raise ValueError(
                "Input file must be a PDF."
            )

        output_dir = self.get_output_dir(pdf_path)

        print("\n" + "=" * 60)
        print(f"PDF: {pdf_path.name}")

        pdf_hash = self.calculate_hash(pdf_path)

        # Check existing MinerU output

        if self.is_processed(output_dir, pdf_hash):

            print(
                "MinerU output already exists. "
                "Skipping MinerU."
            )

            table_count = self.process_tables(
                output_dir,
                pdf_path.name
            )

            return {
                "status": "skipped",
                "output_dir": output_dir,
                "tables_processed": table_count
            }

        with TemporaryDirectory(
            prefix="mineru_"
        ) as temp_dir:

            temp_dir = Path(temp_dir)

            zip_path = temp_dir / "result.zip"

            extracted_dir = temp_dir / "extracted"

            extracted_dir.mkdir()

            # Run MinerU

            self.run_mineru(
                pdf_path,
                zip_path
            )

            # Extract ZIP

            self.extract_zip(
                zip_path,
                extracted_dir
            )

            # Locate document files

            document_root = self.find_document_root(
                extracted_dir
            )

            # Process tables

            table_count = self.process_tables(
                document_root,
                pdf_path.name
            )

            # Create manifest

            manifest = {

                "source_file": pdf_path.name,

                "source_path": str(pdf_path),

                "sha256": pdf_hash,

                "tier": self.tier,

                "status": "completed",

                "processed_at": datetime.now(
                    timezone.utc
                ).isoformat(),

                "engine": "MinerU",

                "table_pipeline": "v1",

                "table_count": table_count,

                "outputs": [
                    str(path.relative_to(document_root))
                    for path in document_root.rglob("*")
                    if path.is_file()
                ]
            }

            manifest_path = (
                document_root / "processing_manifest.json"
            )

            manifest_path.write_text(
                json.dumps(
                    manifest,
                    ensure_ascii=False,
                    indent=4
                ),
                encoding="utf-8"
            )

            # Install final output

            self.install_results(
                document_root,
                output_dir
            )

        print("\nPDF processing completed!")

        print(f"Output: {output_dir}")

        return {
            "status": "completed",
            "output_dir": output_dir,
            "tables_processed": table_count
        }
