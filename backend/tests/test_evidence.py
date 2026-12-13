
import unittest
import uuid

from app.services.evidence import build_evidence
from app.services.hybrid_retrieval import HybridRetrievedChunk


def make_chunk(number: int) -> HybridRetrievedChunk:
    return HybridRetrievedChunk(
        chunk_id=uuid.UUID(int=number),
        document_id=uuid.UUID(int=number + 1000),
        filename=f"document-{number}.pdf",
        chunk_index=number,
        text=f"Evidence text for chunk {number}.",
        page_number=number,
        section_title=f"Section {number}",
        semantic_rank=number,
        keyword_rank=None,
        similarity_score=0.95,
        keyword_score=None,
        rrf_score=1 / (60 + number),
    )


class TestEvidenceBuilder(unittest.TestCase):

    def test_builds_evidence_from_ranked_chunks(self):
        chunks = [make_chunk(1), make_chunk(2)]

        evidence = build_evidence(chunks)

        self.assertEqual(evidence.returned, 2)
        self.assertEqual(len(evidence.items), 2)

    def test_assigns_citation_ids_in_retrieval_order(self):
        evidence = build_evidence([
            make_chunk(5),
            make_chunk(2),
            make_chunk(8),
        ])

        self.assertEqual(
            [item.citation_id for item in evidence.items],
            ["E1", "E2", "E3"],
        )

    def test_preserves_source_provenance(self):
        chunk = make_chunk(1)

        evidence = build_evidence([chunk])
        item = evidence.items[0]

        self.assertEqual(item.chunk_id, chunk.chunk_id)
        self.assertEqual(item.document_id, chunk.document_id)
        self.assertEqual(item.filename, chunk.filename)
        self.assertEqual(item.chunk_index, chunk.chunk_index)
        self.assertEqual(item.page_number, chunk.page_number)
        self.assertEqual(item.section_title, chunk.section_title)
        self.assertEqual(item.text, chunk.text)

    def test_preserves_retrieval_signals(self):
        chunk = make_chunk(1)

        item = build_evidence([chunk]).items[0]

        self.assertEqual(item.semantic_rank, chunk.semantic_rank)
        self.assertEqual(item.keyword_rank, chunk.keyword_rank)
        self.assertEqual(
            item.similarity_score,
            chunk.similarity_score,
        )
        self.assertEqual(item.keyword_score, chunk.keyword_score)
        self.assertEqual(item.rrf_score, chunk.rrf_score)

    def test_empty_results_return_empty_evidence(self):
        evidence = build_evidence([])

        self.assertEqual(evidence.items, [])
        self.assertEqual(evidence.returned, 0)


if __name__ == "__main__":
    unittest.main()
