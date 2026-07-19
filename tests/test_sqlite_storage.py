from pathlib import Path

from database.sqlite_store import SQLiteGovernanceStore


def test_sqlite_store_initializes_schema_and_crud_helpers(tmp_path):
    db_path = tmp_path / "audit.db"
    store = SQLiteGovernanceStore(db_path=str(db_path))

    session_id = store.create_session(
        session_id="session-1",
        user_id="user-1",
        model_version="gemini-test",
        embedding_model="emb-test",
        prompt_version="v1",
        knowledge_base_version="kb-1",
    )

    assert session_id == "session-1"
    assert store.get_session("session-1") is not None

    message_id = store.create_message(
        session_id="session-1",
        role="user",
        content="Hello",
    )
    assert message_id is not None

    trace_id = store.create_trace(
        session_id="session-1",
        prompt="Hello",
        response="Hi",
        trace_data={"status": "ok"},
    )
    assert trace_id is not None

    trace = store.get_trace(trace_id)
    assert trace is not None
    assert trace["prompt"] == "Hello"

    updated = store.update_trace(trace_id, response="Updated")
    assert updated is True
    assert store.get_trace(trace_id)["response"] == "Updated"

    deleted = store.delete_trace(trace_id)
    assert deleted is True
    assert store.get_trace(trace_id) is None
