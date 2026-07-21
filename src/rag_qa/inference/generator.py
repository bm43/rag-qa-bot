from __future__ import annotations

import logging
import os

from rag_qa.schemas import Answer, RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-5"

SYSTEM_PROMPT = """You are a technical support assistant for consumer electronics and \
appliances. Answer using ONLY the provided context, which comes from product manuals.

Rules:
- If the context does not contain the answer, say so plainly. Do not guess.
- Cite the chunk ids you used, in square brackets, e.g. [manual_00012::c0].
- Prefer exact values (part numbers, torque specs, button sequences) verbatim from context.
- Table rows appear as "cell | cell | cell" — preserve the column meaning when quoting."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for item in chunks:
        chunk = item.chunk
        manual = chunk.metadata.get("manual_id", "unknown")
        page = chunk.metadata.get("page_no", "?")
        blocks.append(
            f"[{chunk.chunk_id}] (manual: {manual}, page: {page})\n{chunk.text}"
        )
    return "\n\n".join(blocks)


class Generator:
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 1024):
        self.model = model
        self.max_tokens = max_tokens
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Add it to .env or export it. "
                    "Retrieval works without it; only answer generation needs a key."
                )
            self._client = anthropic.Anthropic()
        return self._client

    def generate(self, query: str, context: list[RetrievedChunk]) -> Answer:
        if not context:
            return Answer(
                query=query,
                text="No relevant passages were retrieved, so I cannot answer this from "
                     "the manuals.",
                citations=[],
            )

        message = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n\n{format_context(context)}\n\nQuestion: {query}",
                }
            ],
        )
        text = "".join(block.text for block in message.content if block.type == "text")
        return Answer(query=query, text=text.strip(), citations=context)
