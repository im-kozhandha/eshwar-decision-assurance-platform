import json
import pytest
from datetime import datetime, timezone
from pathlib import Path

from governance.report_generator import ReportGenerator
from governance.schemas import (
    AuditReport,
    DecisionSummary,
    DecisionTrace,
    DriftEvent,
    KnowledgeGap,
    RetrievedChunk,
    Session,
    TrustAnalysis,
)


def test_report_generator_empty_trace():
    generator = ReportGenerator()
    
    # Passing trace=None should fallback gracefully
    report = generator.generate(
        trace=None,
        summary=None,
        trust_analysis=None,
        timeline=None,
        knowledge_gaps=None,
        drift_events=None,
    )
    
    assert report is not None
    assert "Session" in report
    assert "Question" in report
    assert "Timeline" in report
    assert "Retrieved Documents" in report
    assert "Trust" in report
    assert "Summary" in report
    assert "Knowledge Gaps" in report
    assert "Drift" in report
    assert "Recommendations" in report
    assert "Executive Summary" in report
    assert "Retrieval Statistics" in report
    assert "System Metadata" in report

    # Check fallbacks
    assert report["Session"]["session_id"] == "default-session"
    assert report["Executive Summary"]["trust_score"] == 0.0
    assert report["Executive Summary"]["confidence"] == "Low"
    assert report["Executive Summary"]["weak_retrieval"] is False
    assert report["Retrieval Statistics"]["retrieved_chunks"] == 0
    assert report["Retrieval Statistics"]["latency"] == 0.0


def test_report_generator_weak_retrieval():
    generator = ReportGenerator()
    
    session = Session(session_id="test-session-weak")
    trace = DecisionTrace(
        session=session,
        prompt="What is water temperature?",
        response="Water temperature is 20C.",
        reasoning_metadata={"weak_retrieval": True, "knowledge_base_version": "kb-v2"},
        latency=1.5,
    )
    
    report = generator.generate(
        trace=trace,
        summary=None,
        trust_analysis=None,
        timeline=None,
        knowledge_gaps=None,
        drift_events=None,
    )
    
    assert report["Executive Summary"]["weak_retrieval"] is True
    # Should include a recommendation for weak retrieval
    recs = report["Recommendations"]
    assert any("weak" in r.lower() for r in recs)
    assert report["System Metadata"]["knowledge_base_version"] == "kb-v2"


def test_report_generator_high_trust():
    generator = ReportGenerator()
    
    session = Session(session_id="test-session-high")
    trace = DecisionTrace(
        session=session,
        prompt="Tell me about pump A",
        response="Pump A is a centrifugal pump.",
        latency=0.8,
    )
    trust = TrustAnalysis(
        evidence_strength=0.9,
        retrieval_quality=0.95,
        latency_factor=1.0,
        final_trust_score=95.0,
        confidence_level="High",
        breakdown={"similarity": 0.9, "retrieval": 0.95},
        reasoning="Good retrieval similarity",
    )
    
    report = generator.generate(
        trace=trace,
        summary=None,
        trust_analysis=trust,
        timeline=None,
        knowledge_gaps=None,
        drift_events=None,
    )
    
    assert report["Executive Summary"]["trust_score"] == 95.0
    assert report["Executive Summary"]["confidence"] == "High"
    
    # Assert no warnings or critical alerts in recommendations regarding low trust
    recs = report["Recommendations"]
    assert not any("critical" in r.lower() or "warning" in r.lower() for r in recs)

    # Render markdown and verify it contains positive notes
    md = generator.generate_markdown(report)
    assert "High Trust Score" in md
    assert "95.00%" in md


def test_report_generator_low_trust():
    generator = ReportGenerator()
    
    session = Session(session_id="test-session-low")
    trace = DecisionTrace(
        session=session,
        prompt="Tell me about pump B",
        response="Pump B is unknown.",
        latency=4.2,  # high latency
    )
    trust = TrustAnalysis(
        evidence_strength=0.2,
        retrieval_quality=0.1,
        latency_factor=0.3,
        final_trust_score=35.0,
        confidence_level="Low",
        breakdown={"similarity": 0.2, "retrieval": 0.1},
        reasoning="Weak retrieval match",
    )
    
    report = generator.generate(
        trace=trace,
        summary=None,
        trust_analysis=trust,
        timeline=None,
        knowledge_gaps=None,
        drift_events=None,
    )
    
    assert report["Executive Summary"]["trust_score"] == 35.0
    assert report["Executive Summary"]["confidence"] == "Low"
    
    # Assert low trust recommendations are generated
    recs = report["Recommendations"]
    assert any("critically low" in r.lower() for r in recs)
    # Assert high latency recommendation is generated
    assert any("latency" in r.lower() for r in recs)

    # Render markdown and verify it contains low trust warnings
    md = generator.generate_markdown(report)
    assert "Critically Low Trust Score" in md
    assert "35.00%" in md
    assert "[!CAUTION]" in md


def test_report_generator_serialization():
    generator = ReportGenerator()
    
    session = Session(session_id="test-session-serial")
    chunks = [
        RetrievedChunk(document_name="doc-1.txt", chunk_text="Some text", similarity_score=0.85, retrieval_rank=1),
        RetrievedChunk(document_name="doc-2.txt", chunk_text="More text", similarity_score=0.72, retrieval_rank=2),
    ]
    trace = DecisionTrace(
        session=session,
        retrieved_chunks=chunks,
        prompt="Pump flow rate?",
        response="The rate is 50 gpm.",
        latency=1.2,
    )
    summary = DecisionSummary(
        summary="50 gpm flow rate",
        confidence=85.0,
        explanation="Calculated from doc-1 and doc-2",
    )
    trust = TrustAnalysis(
        evidence_strength=0.8,
        retrieval_quality=0.8,
        latency_factor=0.9,
        final_trust_score=85.0,
        confidence_level="High",
        breakdown={"similarity": 0.8},
        reasoning="Strong match",
    )
    timeline = [
        {"step_name": "Retrieve", "timestamp": "2026-07-17T12:00:00Z", "duration_ms": 100, "metadata": {}},
        {"step_name": "LLM Call", "timestamp": "2026-07-17T12:00:01Z", "duration_ms": 1100, "metadata": {}},
    ]
    gaps = [
        KnowledgeGap(title="Flow Rate limit", description="Missing limit values", severity="medium")
    ]
    drift = [
        DriftEvent(event_type="topic_drift", summary="Shift to flow rates", severity="low")
    ]
    
    report = generator.generate(
        trace=trace,
        summary=summary,
        trust_analysis=trust,
        timeline=timeline,
        knowledge_gaps=gaps,
        drift_events=drift,
        additional_recommendations=["Manually check values"],
    )
    
    # Try serialize to JSON
    json_str = json.dumps(report, default=str)
    deserialized = json.loads(json_str)
    
    assert deserialized["Session"]["session_id"] == "test-session-serial"
    assert len(deserialized["Retrieved Documents"]) == 2
    assert deserialized["Retrieval Statistics"]["retrieved_chunks"] == 2
    assert deserialized["Retrieval Statistics"]["average_similarity"] == 0.785  # (0.85 + 0.72) / 2
    assert deserialized["Retrieval Statistics"]["highest_similarity"] == 0.85
    assert deserialized["Retrieval Statistics"]["unique_documents"] == 2
    assert deserialized["Retrieval Statistics"]["latency"] == 1.2
    assert len(deserialized["Knowledge Gaps"]) == 1
    assert len(deserialized["Drift"]) == 1
    assert "Manually check values" in deserialized["Recommendations"]


def test_report_generator_markdown_generation():
    generator = ReportGenerator()
    
    session = Session(session_id="test-session-md")
    trace = DecisionTrace(session=session, prompt="Hi", response="Hello", latency=0.5)
    summary = DecisionSummary(summary="Hello", confidence=90.0, explanation="Greeting response")
    trust = TrustAnalysis(
        evidence_strength=0.9,
        retrieval_quality=0.9,
        latency_factor=0.95,
        final_trust_score=90.0,
        confidence_level="High",
        breakdown={"similarity": 0.9},
        reasoning="Good match",
    )
    
    # 1. Test markdown generation from report dictionary
    report_dict = generator.generate(trace=trace, summary=summary, trust_analysis=trust)
    md_from_dict = generator.generate_markdown(report_dict)
    assert md_from_dict is not None
    assert "# Decision Assurance Platform" in md_from_dict
    assert "test-session-md" in md_from_dict
    assert "## Executive Summary" in md_from_dict
    assert "## Decision Summary" in md_from_dict

    # 2. Test markdown generation from AuditReport object
    audit_report = AuditReport(
        report_id="rep-test-md",
        generated_at=datetime.now(timezone.utc),
        session_id="test-session-md",
        decision_trace=trace,
        decision_summary=summary,
        trust_analysis=trust,
    )
    md_from_obj = generator.generate_markdown(audit_report)
    assert md_from_obj is not None
    assert "# Decision Assurance Platform" in md_from_obj
    assert "test-session-md" in md_from_obj


def test_report_generator_pdf_stub():
    generator = ReportGenerator()
    report_dict = generator.generate(trace=None)
    
    with pytest.raises(NotImplementedError) as exc_info:
        generator.generate_pdf(report_dict, "report.pdf")
        
    assert "PDF generation is not yet implemented" in str(exc_info.value)
