"""
Naive chunking baselines for comparison.
"""

from typing import List

from optisplit.tokenizer import count_tokens, get_encoder


class FixedSizeSplitter:
    """
    Fixed-size token-window chunker with optional overlap.
    Splits at exact token boundaries regardless of semantic content.
    This is the most common baseline approach.
    """

    def __init__(self, chunk_size: int = 256, overlap: int = 0):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> List[str]:
        enc = get_encoder()
        tokens = enc.encode(text)
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = enc.decode(chunk_tokens).strip()
            if chunk_text:
                chunks.append(chunk_text)
            start += self.chunk_size - self.overlap
        return chunks


class RecursiveSplitter:
    """
    Recursive character splitter (LangChain-style).
    Tries to split on paragraph breaks, then sentence breaks,
    then falls back to mid-sentence splitting at token boundaries.
    """

    def __init__(self, chunk_size: int = 256, overlap: int = 0):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = ["\n\n", "\n", ". ", "! ", "? ", " "]

    def split(self, text: str) -> List[str]:
        return self._recursive_split(text, self.separators)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if count_tokens(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # Try each separator in order of preference
        for sep in separators:
            if sep in text:
                parts = text.split(sep)
                chunks = []
                current = ""

                for part in parts:
                    candidate = current + sep + part if current else part
                    if count_tokens(candidate) <= self.chunk_size:
                        current = candidate
                    else:
                        if current.strip():
                            chunks.append(current.strip())
                        current = part

                if current.strip():
                    chunks.append(current.strip())

                if chunks:
                    return chunks

        # Final fallback: hard split at token boundary
        enc = get_encoder()
        tokens = enc.encode(text)
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_text = enc.decode(tokens[start:end]).strip()
            if chunk_text:
                chunks.append(chunk_text)
            start += self.chunk_size - self.overlap
        return chunks
