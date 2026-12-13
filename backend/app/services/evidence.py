
from app.schemas.evidence import EvidenceCollection, EvidenceItem
from app.services.hybrid_retrieval import HybridRetrievedChunk


def build_evidence(
    chunks: list[HybridRetrievedChunk],
) -> EvidenceCollection:
    """Convert ranked retrieval results into traceable evidence.

    Citation IDs are assigned according to the final hybrid ranking.
    They are local to this evidence collection and are not persistent IDs.
    """

    items = [
        EvidenceItem(
            citation_id=f"E{index}",
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            semantic_rank=chunk.semantic_rank,
            keyword_rank=chunk.keyword_rank,
            similarity_score=chunk.similarity_score,
            keyword_score=chunk.keyword_score,
            rrf_score=chunk.rrf_score,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]

    return EvidenceCollection(
        items=items,
        returned=len(items),
    )
