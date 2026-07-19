from pathlib import Path

from governance.auditor import DecisionAuditor
from utils.config import Settings


def test_decision_auditor_wraps_rag_pipeline_and_collects_trace(monkeypatch):
    settings = Settings(
        google_api_key="test-key",
        gemini_model="gemini-test-model",
        gemini_max_tokens=512,
        gemini_temperature=0.1,
        chroma_persist_dir=Path("/tmp/chroma"),
        chroma_collection="test",
        embedding_model="sentence-transformers-test",
        rag_top_k=3,
        rag_score_threshold=1.0,
        chunk_size=500,
        chunk_overlap=50,
    )

    expected = {
        "answer": "This is the original answer",
        "sources": ["doc-a"],
        "retrieval_weak": False,
        "chunks_used": 1,
    }

    def fake_rag(question, chat_history=None, settings=None):
        assert question == "Why is my motor overheating?"
        return expected

    monkeypatch.setattr("governance.auditor.rag_pipeline.ask", fake_rag)
    monkeypatch.setattr("governance.auditor.rag_pipeline.retrieve_scored", lambda *args, **kwargs: [])
    monkeypatch.setattr("governance.auditor.rag_pipeline._is_weak_retrieval", lambda scored, cfg: True)
    monkeypatch.setattr("governance.auditor.rag_pipeline.format_context", lambda scored: "")
    monkeypatch.setattr("governance.auditor.rag_pipeline.build_prompt", lambda question, context, weak, chat_history=None: "prompt")

    auditor = DecisionAuditor(settings=settings, prompt_version="v3", knowledge_base_version="kb-test")
    result = auditor.ask("Why is my motor overheating?")

    assert result == expected
    assert auditor.last_trace is not None
    assert auditor.last_trace.response == expected["answer"]
    assert auditor.last_trace.session.session_id
    assert auditor.last_summary is not None
    assert auditor.last_trust_analysis is not None
    assert auditor.database_writer.records
