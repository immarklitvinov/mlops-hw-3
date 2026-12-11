"""Split a document into chunks by sentences, keeping character offsets into the source text."""
import re
from dataclasses import dataclass

_SENTENCE = re.compile(r"[^.!?]+(?:[.!?]+|$)")


@dataclass(frozen=True)
class Chunk:
    chunk_no: int
    text: str
    char_start: int  # offsets into the original document text: text == source[char_start:char_end]
    char_end: int


def _sentence_spans(text: str, max_chars: int) -> list[tuple[int, int]]:
    spans = []
    for m in _SENTENCE.finditer(text):
        start, end = m.start(), m.end()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        # a single sentence longer than max_chars is cut into hard windows
        while end - start > max_chars:
            spans.append((start, start + max_chars))
            start += max_chars
        if end > start:
            spans.append((start, end))
    return spans


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[Chunk]:
    """Greedy packing of whole sentences into chunks of at most max_chars.

    The next chunk starts at the earliest sentence of the previous chunk that lies
    within the last overlap_chars characters, so neighbouring chunks share context.
    """
    spans = _sentence_spans(text, max_chars)
    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        start = spans[i][0]
        j = i
        while j + 1 < len(spans) and spans[j + 1][1] - start <= max_chars:
            j += 1
        end = spans[j][1]
        chunks.append(Chunk(len(chunks), text[start:end], start, end))
        if j + 1 >= len(spans):
            break
        nxt = j + 1
        for k in range(i + 1, j + 1):  # earliest sentence inside the overlap window
            if end - spans[k][0] <= overlap_chars:
                nxt = k
                break
        i = nxt
    return chunks
