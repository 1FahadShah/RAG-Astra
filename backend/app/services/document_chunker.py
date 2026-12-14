
from dataclasses import dataclass

from app.services.document_parser import ExtractionResult


@dataclass(frozen=True)
class DocumentChunk:
    """A chunk of extracted text with its original source provenance."""

    chunk_index: int
    text: str
    page_number: int | None = None
    section_title: str | None = None

    @property
    def char_count(self) -> int:
        """Return the number of Unicode characters in the chunk."""
        return len(self.text)


def _find_chunk_end(
    text: str,
    start: int,
    chunk_size: int,
) -> int:
    """Find a chunk end that preferably preserves complete words."""
    text_length = len(text)
    end = min(start + chunk_size, text_length)

    if end >= text_length:
        return end

    # Prefer a whitespace boundary in the latter half of the window.
    search_start = start + chunk_size // 2

    boundary = max(
        text.rfind(" ", search_start, end),
        text.rfind("\n", search_start, end),
        text.rfind("\t", search_start, end),
        text.rfind("\r", search_start, end),
    )

    if boundary > start:
        return boundary

    # If no suitable boundary exists in the latter half,
    # use the last available whitespace before the limit.
    boundary = max(
        text.rfind(" ", start, end),
        text.rfind("\n", start, end),
        text.rfind("\t", start, end),
        text.rfind("\r", start, end),
    )

    if boundary > start:
        return boundary

    # A single unbroken token may exceed the chunk size.
    # In that case, a hard boundary is unavoidable.
    return end


def _find_next_start(
    text: str,
    start: int,
    end: int,
    overlap: int,
) -> int:
    """Calculate the next start while avoiding partial words."""
    next_start = max(start + 1, end - overlap)

    if next_start >= end:
        return next_start

    # If the calculated position is inside a word,
    # advance to the next whitespace boundary.
    if (
        not text[next_start].isspace()
        and not text[next_start - 1].isspace()
    ):
        while next_start < end and not text[next_start].isspace():
            next_start += 1

    # Skip whitespace so the next chunk starts at a word.
    while next_start < end and text[next_start].isspace():
        next_start += 1

    return next_start


def _split_text(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split text into bounded, overlapping character-based chunks."""
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = _find_chunk_end(
            text=text,
            start=start,
            chunk_size=chunk_size,
        )

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = _find_next_start(
            text=text,
            start=start,
            end=end,
            overlap=overlap,
        )

        if next_start <= start:
            raise RuntimeError("Chunking failed to make forward progress.")

        start = next_start

    return chunks


def chunk_document(
    extraction: ExtractionResult,
    chunk_size: int = 2000,
    overlap: int = 200,
) -> list[DocumentChunk]:
    """Create ordered chunks while preserving source provenance.

    Chunk sizing is character-based, not token-based.

    Chunks prefer complete word boundaries. Splitting a word is
    unavoidable when an individual unbroken token exceeds the
    configured chunk size.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    chunks: list[DocumentChunk] = []

    for unit in extraction.units:
        for text in _split_text(unit.text, chunk_size, overlap):
            chunks.append(
                DocumentChunk(
                    chunk_index=len(chunks),
                    text=text,
                    page_number=unit.page_number,
                    section_title=unit.section_title,
                )
            )

    return chunks
