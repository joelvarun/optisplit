"""Boundary candidate detection for text splitting."""

import re
from typing import List, Tuple


def detect_sentence_boundaries(text: str) -> List[int]:
    """
    Detect sentence boundary positions in text.
    Returns character offsets where splits can occur (end of sentences).
    """
    # Match sentence-ending punctuation followed by whitespace or end
    pattern = r'[.!?]+[\s]+'
    boundaries = [0]
    for match in re.finditer(pattern, text):
        pos = match.end()
        if pos < len(text):
            boundaries.append(pos)
    boundaries.append(len(text))
    return boundaries


def detect_paragraph_boundaries(text: str) -> List[int]:
    """
    Detect paragraph boundary positions (double newlines).
    Returns character offsets where splits can occur.
    """
    pattern = r'\n\s*\n'
    boundaries = [0]
    for match in re.finditer(pattern, text):
        pos = match.end()
        if pos < len(text):
            boundaries.append(pos)
    boundaries.append(len(text))
    return boundaries


def detect_all_boundaries(text: str) -> List[int]:
    """
    Detect all candidate boundary positions, combining sentence
    and paragraph boundaries. Returns sorted, deduplicated list.
    """
    sent = set(detect_sentence_boundaries(text))
    para = set(detect_paragraph_boundaries(text))
    combined = sorted(sent | para)
    return combined


def extract_segments(text: str, boundaries: List[int]) -> List[Tuple[int, int, str]]:
    """
    Extract text segments between consecutive boundaries.
    Returns list of (start, end, text) tuples.
    """
    segments = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        segment_text = text[start:end]
        if segment_text.strip():
            segments.append((start, end, segment_text))
    return segments
