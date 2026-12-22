"""Tests for Hybrid Policy RAG retrieval and citation integrity."""

from payguard.rag import PolicyRAGRetriever, load_policy_chunks


def test_policy_chunks_have_ids() -> None:
    chunks = load_policy_chunks()
    assert len(chunks) >= 12
    assert any(c.policy_id == "ATO-301" for c in chunks)
    assert any(c.policy_id == "RAI-502" for c in chunks)


def test_rag_retrieves_expected_policies() -> None:
    rag = PolicyRAGRetriever(enable_hf_embeddings=False)
    res_ring = rag.retrieve("shared device shared ip fraud ring", top_k=3)
    assert "ATO-301" in [r["policy_id"] for r in res_ring]

    res_pii = rag.retrieve("redact card numbers emails phone numbers SSN", top_k=3)
    assert "RAI-501" in [r["policy_id"] for r in res_pii]
