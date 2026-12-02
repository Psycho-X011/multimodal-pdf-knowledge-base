class ContextBuilder:

    def __init__(self, max_context_chars=15000):
        self.max_context_chars = max_context_chars

    def build(self, retrieved_chunks):

        if not retrieved_chunks:
            return "No relevant information was found in the document."

        context_parts = []
        current_length = 0

        for index, chunk in enumerate(retrieved_chunks, start=1):

            content = chunk.get("content", "").strip()

            if not content:
                continue

            metadata = chunk.get("metadata", {})

            source = metadata.get("source", "Unknown")
            page_start = metadata.get("page_start", "?")
            page_end = metadata.get("page_end", page_start)

            section = metadata.get("section_path", [])

            section_text = (
                " > ".join(section)
                if isinstance(section, list)
                else str(section)
            )

            part = (
                f"[Source {index}]\n"
                f"Document: {source}\n"
                f"Pages: {page_start}-{page_end}\n"
                f"Section: {section_text}\n"
                f"Content:\n{content}\n"
            )

            if current_length + len(part) > self.max_context_chars:
                break

            context_parts.append(part)
            current_length += len(part)

        return "\n\n".join(context_parts)