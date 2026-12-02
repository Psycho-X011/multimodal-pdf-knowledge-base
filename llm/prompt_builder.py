class PromptBuilder:

    def build(self, question, context):

        return f"""
You are a document question-answering assistant.

Answer the user's question using ONLY the provided document context.

Rules:
1. Do not invent information.
2. If the answer is not in the context, explicitly say so.
3. Preserve important numbers, dates and units.
4. Mention the source page when possible.
5. Answer clearly and directly.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""