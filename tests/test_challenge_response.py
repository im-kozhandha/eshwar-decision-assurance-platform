import json
import pytest

from governance.challenge_response import ChallengeResponseGenerator
from governance.schemas import (
    DecisionSummary,
    DecisionTrace,
    RetrievedChunk,
    Session,
    TrustAnalysis,
)


def test_challenge_response_high_trust():
    generator = ChallengeResponseGenerator()
    
    session = Session(session_id="session-high", model_version="gemini-test", embedding_model="emb-test", prompt_version="v2")
    chunks = [
        RetrievedChunk(document_name="pump_spec_a.pdf", chunk_text="Operating temperature is 10-50C.", similarity_score=0.92, retrieval_rank=1)
    ]
    trace = DecisionTrace(
        session=session,
        retrieved_chunks=chunks,
        prompt="What is pump A operating temp?",
        response="10 to 50C.",
        reasoning_metadata={"weak_retrieval": False, "knowledge_base_version": "kb-v1"},
        latency=0.5,
    )
    summary = DecisionSummary(summary="10-50C", confidence=92.0, explanation="Extracted from pump_spec_a.pdf")
    trust = TrustAnalysis(
        evidence_strength=0.92,
        retrieval_quality=1.0,
        latency_factor=1.0,
        final_trust_score=92.0,
        confidence_level="High",
        breakdown={"similarity": 0.92},
        reasoning="Strong context match",
    )
    
    response = generator.generate(trace, summary, trust)
    
    assert response is not None
    exec_sum = response["Executive Summary"]
    assert exec_sum["trust_score"] == 92.0
    assert exec_sum["confidence_level"] == "High"
    assert exec_sum["weak_retrieval_status"] is False
    
    # Check that document names are listed in Evidence Used
    evidence = response["Evidence Used"]
    assert len(evidence) == 1
    assert evidence[0]["document_name"] == "pump_spec_a.pdf"
    assert evidence[0]["similarity_score"] == 0.92
    
    # Check explanations
    tech_exp = response["Technical Explanation"]
    user_exp = response["End User Explanation"]
    assert "RAG (Retrieval-Augmented Generation)" in tech_exp
    assert "pump_spec_a.pdf" in user_exp
    assert "high confidence" in user_exp.lower()


def test_challenge_response_low_trust():
    generator = ChallengeResponseGenerator()
    
    session = Session(session_id="session-low", model_version="gemini-test")
    chunks = [
        RetrievedChunk(document_name="manual_b.pdf", chunk_text="flow details", similarity_score=0.1, retrieval_rank=1)
    ]
    trace = DecisionTrace(
        session=session,
        retrieved_chunks=chunks,
        prompt="Pump flow rate?",
        response="Flow rate is 100gpm.",
        reasoning_metadata={"weak_retrieval": True},
        latency=3.5,
    )
    summary = DecisionSummary(summary="100gpm", confidence=30.0, explanation="Assumed value")
    trust = TrustAnalysis(
        evidence_strength=0.1,
        retrieval_quality=0.2,
        latency_factor=0.4,
        final_trust_score=30.0,
        confidence_level="Low",
        breakdown={"similarity": 0.1},
        reasoning="Weak retrieval match",
    )
    
    response = generator.generate(trace, summary, trust)
    
    exec_sum = response["Executive Summary"]
    assert exec_sum["trust_score"] == 30.0
    assert exec_sum["confidence_level"] == "Low"
    assert exec_sum["weak_retrieval_status"] is True
    
    user_exp = response["End User Explanation"]
    assert "low" in user_exp.lower()
    assert "double-checking" in user_exp.lower()


def test_challenge_response_weak_retrieval():
    generator = ChallengeResponseGenerator()
    
    session = Session(session_id="session-weak")
    chunks = [
        RetrievedChunk(document_name="manual.pdf", chunk_text="Flow details", similarity_score=0.4, retrieval_rank=1)
    ]
    trace = DecisionTrace(
        session=session,
        retrieved_chunks=chunks,
        prompt="How to prime pump?",
        response="Fill with water.",
        reasoning_metadata={"weak_retrieval": True},
    )
    
    response = generator.generate(trace, None, None)
    
    exec_sum = response["Executive Summary"]
    assert exec_sum["weak_retrieval_status"] is True
    
    user_exp = response["End User Explanation"]
    assert "do not fully cover" in user_exp


def test_challenge_response_empty_retrieval():
    generator = ChallengeResponseGenerator()
    
    session = Session(session_id="session-empty")
    trace = DecisionTrace(session=session, prompt="How to prime pump?", response="Fill with water.")
    
    response = generator.generate(trace, None, None)
    
    evidence = response["Evidence Used"]
    assert len(evidence) == 0
    
    user_exp = response["End User Explanation"]
    assert "could not find any matches" in user_exp
    assert "general assistance" in user_exp


def test_challenge_response_missing_metadata():
    generator = ChallengeResponseGenerator()
    
    # test generator.generate with completely default/None parameters
    response = generator.generate(None, None, None)
    
    assert response is not None
    assert "Executive Summary" in response
    assert response["Executive Summary"]["question"] == ""
    assert response["Executive Summary"]["trust_score"] == 0.0
    assert response["Executive Summary"]["confidence_level"] == "Low"
    assert response["Executive Summary"]["weak_retrieval_status"] is False
    assert response["System Metadata"]["llm_model"] == "unknown"


def test_challenge_response_serialization():
    generator = ChallengeResponseGenerator()
    
    session = Session(session_id="session-serial")
    trace = DecisionTrace(session=session, prompt="Hi", response="Hello")
    
    response = generator.generate(trace, None, None)
    
    # Verify exact top-level keys
    expected_keys = {
        "Executive Summary",
        "Decision Path",
        "Evidence Used",
        "AI Response",
        "Trust Analysis",
        "Technical Explanation",
        "End User Explanation",
        "System Metadata",
        "Limitations",
        "Disclaimer",
    }
    assert set(response.keys()) == expected_keys
    
    # Verify JSON serialization works without error
    json_str = json.dumps(response, default=str)
    deserialized = json.loads(json_str)
    assert deserialized["Disclaimer"].startswith("Disclaimer:")
