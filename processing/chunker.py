import json
import re
import hashlib

import tiktoken

from pathlib import Path


class ContentChunker:

    def __init__(
        self,
        chunk_size=500,
        chunk_overlap=0,
        encoding_name="cl100k_base"
    ):

        self.chunk_size = chunk_size
        self.chunk_overlap = 0

        self.encoder = tiktoken.get_encoding(encoding_name)

        self.chunks = []

        self.current_section = []
        self.current_text = []
        self.current_pages = []
        self.current_types = []

        self.document_name = None
        self.source = None

        self.duplicate_chunks = []

        # Repeated page information that should not
        # enter the knowledge base.
        self.ignored_patterns = [
            r"Dr\.\s*Saeed\s+Talebi",
            r"Course\s*1153133",
            r"October\s+\d{1,2},\s+\d{4}"
        ]

    # --------------------------------------------------
    # TEXT CLEANING
    # --------------------------------------------------

    def clean_text(self, text):

        if not text:
            return ""

        text = str(text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # --------------------------------------------------
    # IGNORE REPEATED PAGE INFORMATION
    # --------------------------------------------------

    def is_ignored_block(self, text):

        if not text:
            return True

        for pattern in self.ignored_patterns:

            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):
                return True

        return False

    # --------------------------------------------------
    # TOKEN COUNT
    # --------------------------------------------------

    def count_tokens(self, text):

        return len(
            self.encoder.encode(text)
        )

    # --------------------------------------------------
    # CHUNK ID
    # --------------------------------------------------

    def generate_chunk_id(self, index, content):

        unique_text = (
            f"{self.document_name}_{index}_{content}"
        )

        return hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

    # --------------------------------------------------
    # SECTION PATH
    # --------------------------------------------------

    def get_section_path(self):

        return list(self.current_section)

    # --------------------------------------------------
    # RESET TEXT BUFFER
    # --------------------------------------------------

    def reset_text_buffer(self):

        self.current_text = []
        self.current_pages = []
        self.current_types = []

    # --------------------------------------------------
    # ADD TEXT PIECE
    # --------------------------------------------------

    def add_text_piece(self, text, page, block_type):

        text = self.clean_text(text)

        if not text:
            return

        if self.current_text:

            combined = " ".join(
                self.current_text + [text]
            )

            if self.count_tokens(combined) > self.chunk_size:
                self.flush_text()

        self.current_text.append(text)
        self.current_pages.append(page)
        self.current_types.append(block_type)

    # --------------------------------------------------
    # SPLIT LONG TEXT
    # --------------------------------------------------

    def split_long_text(self, text):

        sentences = re.split(
            r"(?<=[.!?؟])\s+",
            text
        )

        pieces = []
        current_piece = ""

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            candidate = (
                f"{current_piece} {sentence}".strip()
            )

            if self.count_tokens(candidate) <= self.chunk_size:

                current_piece = candidate

            else:

                if current_piece:
                    pieces.append(current_piece)

                current_piece = ""

                if self.count_tokens(sentence) > self.chunk_size:

                    words = sentence.split()
                    word_buffer = ""

                    for word in words:

                        candidate = (
                            f"{word_buffer} {word}".strip()
                        )

                        if self.count_tokens(candidate) > self.chunk_size:

                            if word_buffer:
                                pieces.append(word_buffer)

                            word_buffer = word

                        else:

                            word_buffer = candidate

                    current_piece = word_buffer

                else:

                    current_piece = sentence

        if current_piece:
            pieces.append(current_piece)

        return pieces

    # --------------------------------------------------
    # ADD TEXT
    # --------------------------------------------------

    def add_text(self, text, page, block_type):

        text = self.clean_text(text)

        if not text:
            return

        if self.count_tokens(text) > self.chunk_size:

            self.flush_text()

            pieces = self.split_long_text(text)

            for piece in pieces:

                self.add_text_piece(
                    piece,
                    page,
                    block_type
                )

            return

        self.add_text_piece(
            text,
            page,
            block_type
        )

    # --------------------------------------------------
    # FLUSH TEXT
    # --------------------------------------------------

    def flush_text(self):

        if not self.current_text:
            return

        content = " ".join(
            self.current_text
        ).strip()

        if not content:

            self.reset_text_buffer()
            return

        pages = sorted(
            set(self.current_pages)
        )

        self.chunks.append({

            "content_type": "text",

            "content": content,

            "metadata": {

                "source": self.source,

                "document": self.document_name,

                "page_start": min(pages),

                "page_end": max(pages),

                "pages": pages,

                "section_path": self.get_section_path(),

                "block_types": sorted(
                    set(self.current_types)
                ),

                "token_count": self.count_tokens(content)

            }

        })

        self.reset_text_buffer()

    # --------------------------------------------------
    # ADD STRUCTURED CONTENT
    # --------------------------------------------------

    def add_structured_block(self, block, page):

        block_type = block.get(
            "type",
            "unknown"
        )

        content = self.clean_text(
            block.get("content", "")
        )

        captions = block.get("captions", [])
        footnotes = block.get("footnotes", [])

        image_source = block.get("image_source")

        if not isinstance(captions, list):
            captions = []

        if not isinstance(footnotes, list):
            footnotes = []

        captions = [
            self.clean_text(item)
            for item in captions
            if self.clean_text(item)
        ]

        footnotes = [
            self.clean_text(item)
            for item in footnotes
            if self.clean_text(item)
        ]

        # ----------------------------------------------
        # TEXT
        # ----------------------------------------------

        if block_type == "text":

            if not content:
                return

            if (
                block.get("continues_prev")
                and self.current_text
            ):

                self.current_text[-1] += " " + content

                if self.current_pages:
                    self.current_pages.append(page)

                return

            self.add_text(
                content,
                page,
                block_type
            )

                # ----------------------------------------------
        # PAGE FOOTNOTES
        # ----------------------------------------------

        elif block_type == "page_footnote":

            if not content:
                return

            if self.is_ignored_block(content):
                return

            # Ignore short diagram labels and isolated figure annotations.
            # Ignore isolated diagram labels without sentence structure.
            # Count meaningful words, excluding mathematical symbols and short labels.
            meaningful_words = re.findall(
                r"[A-Za-zآ-ی]{3,}",
                content
            )

            if len(meaningful_words) < 6:
                return

            self.flush_text()

            self.add_text(
                content,
                page,
                block_type
            )

            self.flush_text()
        # ----------------------------------------------
        # HEADINGS
        # ----------------------------------------------

        elif block_type in (
            "doc_title",
            "paragraph_title"
        ):

            if not content:
                return

            self.flush_text()

            if block_type == "doc_title":

                if not self.current_section:

                    self.current_section = [content]

                elif self.current_section[0] != content:

                    self.current_section = [content]

            else:

                try:
                    level = int(block.get("level", 2))
                except (TypeError, ValueError):
                    level = 2

                level = max(1, level)

                self.current_section = (
                    self.current_section[:level - 1]
                )

                self.current_section.append(content)

        # ----------------------------------------------
        # TABLES
        # ----------------------------------------------

        elif block_type == "table":

            self.flush_text()

            if content:

                self.add_structured_chunk(
                    content_type="table",
                    content=content,
                    page=page,
                    block_type="table",
                    image_source=image_source,
                    captions=captions,
                    footnotes=footnotes
                )

        # ----------------------------------------------
        # CHARTS
        # ----------------------------------------------

        elif block_type == "chart":

            self.flush_text()

            chart_text = "\n".join(
                [content] + captions + footnotes
            ).strip()

            if chart_text:

                self.add_structured_chunk(
                    content_type="chart",
                    content=chart_text,
                    page=page,
                    block_type="chart",
                    image_source=image_source,
                    captions=captions,
                    footnotes=footnotes
                )

        # ----------------------------------------------
        # IMAGES
        # ----------------------------------------------

        elif block_type == "image":

            self.flush_text()

            image_text = "\n".join(
                [content] + captions + footnotes
            ).strip()

            if image_text:

                self.add_structured_chunk(
                    content_type="image",
                    content=image_text,
                    page=page,
                    block_type="image",
                    image_source=image_source,
                    captions=captions,
                    footnotes=footnotes
                )

    # --------------------------------------------------
    # ADD STRUCTURED CHUNK
    # --------------------------------------------------

    def add_structured_chunk(
        self,
        content_type,
        content,
        page,
        block_type,
        image_source=None,
        captions=None,
        footnotes=None
    ):

        self.chunks.append({

            "content_type": content_type,

            "content": content,

            "metadata": {

                "source": self.source,

                "document": self.document_name,

                "page_start": page,

                "page_end": page,

                "pages": [page],

                "section_path": self.get_section_path(),

                "block_types": [block_type],

                "image_source": image_source,

                "captions": captions or [],

                "footnotes": footnotes or [],

                "token_count": self.count_tokens(content)

            }

        })

    # --------------------------------------------------
    # DUPLICATE DETECTION
    # --------------------------------------------------

    def detect_duplicate_chunks(self):

        seen = {}

        self.duplicate_chunks = []

        for index, chunk in enumerate(self.chunks):

            content = chunk["content"]

            normalized = self.clean_text(
                content
            ).lower()

            content_hash = hashlib.sha256(
                normalized.encode("utf-8")
            ).hexdigest()

            if content_hash in seen:

                self.duplicate_chunks.append({

                    "chunk_index": index,

                    "duplicate_of": seen[content_hash],

                    "content_type": chunk["content_type"]

                })

            else:

                seen[content_hash] = index

        return self.duplicate_chunks

    # --------------------------------------------------
    # PROCESS DOCUMENT
    # --------------------------------------------------

    def process(self, input_path, output_path=None):

        input_path = Path(input_path)

        if not input_path.exists():

            raise FileNotFoundError(
                f"Input file not found: {input_path}"
            )

        with open(
            input_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        self.document_name = input_path.parent.name
        self.source = input_path.name

        self.chunks = []
        self.duplicate_chunks = []

        self.current_section = []

        self.reset_text_buffer()

        pages = data.get("pages", [])

        # PROCESS DOCUMENT IN READING ORDER
        for page_data in pages:

            page = page_data.get(
                "page_idx",
                0
            ) + 1

            blocks = page_data.get(
                "blocks",
                []
            )

            for block in blocks:

                self.add_structured_block(
                    block,
                    page
                )

        self.flush_text()

        # FINALIZE CHUNKS
        for index, chunk in enumerate(self.chunks):

            chunk["chunk_id"] = self.generate_chunk_id(
                index,
                chunk["content"]
            )

            chunk["metadata"]["chunk_index"] = index

        # DETECT DUPLICATES WITHOUT DELETING THEM
        duplicates = self.detect_duplicate_chunks()

        result = {

            "document": self.document_name,

            "source": self.source,

            "total_chunks": len(self.chunks),

            "duplicate_chunks": duplicates,

            "chunks": self.chunks

        }

        # SAVE
        if output_path is None:

            output_path = (
                input_path.parent / "chunks.json"
            )

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2
            )

        # ----------------------------------------------
        # REPORT
        # ----------------------------------------------

        print("=" * 50)
        print("CHUNKING COMPLETED")
        print("=" * 50)

        print(f"Document: {self.document_name}")

        print(f"Total chunks: {len(self.chunks)}")

        for content_type in (
            "text",
            "table",
            "chart",
            "image"
        ):

            count = sum(
                1
                for chunk in self.chunks
                if chunk["content_type"] == content_type
            )

            print(f"{content_type}: {count}")

        print(
            f"Duplicate chunks detected: {len(duplicates)}"
        )

        print(f"Output: {output_path}")

        return result