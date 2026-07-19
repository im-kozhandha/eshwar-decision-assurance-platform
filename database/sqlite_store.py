"""SQLite persistence helpers for governance artifacts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class SQLiteGovernanceStore:
    """Store governance records in SQLite with foreign keys and indexes."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or "database/audit.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connect()
        self.initialize_schema()

    def _connect(self) -> None:
        self.conn = sqlite3.connect(self.db_path,check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")

    def initialize_schema(self) -> None:
        """Create tables and indexes for governance data."""
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT,
                model_version TEXT,
                embedding_model TEXT,
                prompt_version TEXT,
                knowledge_base_version TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON sessions(created_at);

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at);

            CREATE TABLE IF NOT EXISTS retrievals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                document_name TEXT,
                chunk_text TEXT,
                similarity_score REAL,
                retrieval_rank INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_retrievals_session_id ON retrievals(session_id);
            CREATE INDEX IF NOT EXISTS idx_retrievals_created_at ON retrievals(created_at);

            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                input_payload TEXT,
                output_payload TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_tool_calls_session_id ON tool_calls(session_id);
            CREATE INDEX IF NOT EXISTS idx_tool_calls_created_at ON tool_calls(created_at);

            CREATE TABLE IF NOT EXISTS traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                prompt TEXT,
                response TEXT,
                trace_data TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_traces_session_id ON traces(session_id);
            CREATE INDEX IF NOT EXISTS idx_traces_created_at ON traces(created_at);

            CREATE TABLE IF NOT EXISTS trust_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                score REAL NOT NULL,
                confidence TEXT,
                explanation TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_trust_scores_session_id ON trust_scores(session_id);
            CREATE INDEX IF NOT EXISTS idx_trust_scores_created_at ON trust_scores(created_at);

            CREATE TABLE IF NOT EXISTS knowledge_gaps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                gap_type TEXT NOT NULL,
                description TEXT NOT NULL,
                recommendation TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_knowledge_gaps_session_id ON knowledge_gaps(session_id);
            CREATE INDEX IF NOT EXISTS idx_knowledge_gaps_created_at ON knowledge_gaps(created_at);

            CREATE TABLE IF NOT EXISTS drift_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                drift_type TEXT NOT NULL,
                severity TEXT,
                description TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_drift_events_session_id ON drift_events(session_id);
            CREATE INDEX IF NOT EXISTS idx_drift_events_created_at ON drift_events(created_at);

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                rating INTEGER,
                comment TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_feedback_session_id ON feedback(session_id);
            CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback(created_at);

            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                report_type TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_reports_session_id ON reports(session_id);
            CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports(created_at);
            """
        )
        self.conn.commit()

    def _now(self) -> str:
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat()

    def _json_dumps(self, value: Any) -> str:
        return json.dumps(value, default=str)

    def _json_loads(self, value: str | None) -> Any:
        if not value:
            return None
        return json.loads(value)

    def create_session(
        self,
        *,
        session_id: str,
        user_id: str | None = None,
        model_version: str | None = None,
        embedding_model: str | None = None,
        prompt_version: str | None = None,
        knowledge_base_version: str | None = None,
    ) -> str:
        now = self._now()
        self.conn.execute(
            """
            INSERT INTO sessions (
                session_id, user_id, model_version, embedding_model, prompt_version,
                knowledge_base_version, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO NOTHING
            """,
            (
                session_id,
                user_id,
                model_version,
                embedding_model,
                prompt_version,
                knowledge_base_version,
                now,
                now,
            ),
        )
        self.conn.commit()
        return session_id

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def create_message(self, *, session_id: str, role: str, content: str) -> int:
        now = self._now()
        cursor = self.conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, now),
        )
        self.conn.commit()
        assert cursor.lastrowid is not None
        return cursor.lastrowid
    
    def create_retrieval(
        self,
        *,
        session_id: str,
        document_name: str,
        chunk_text: str,
        similarity_score: float,
        retrieval_rank: int,
    ) -> int:
        """Persist a retrieved knowledge chunk."""
        now = self._now()

        cursor = self.conn.execute(
            """
            INSERT INTO retrievals (
                session_id,
                document_name,
                chunk_text,
                similarity_score,
                retrieval_rank,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                document_name,
                chunk_text,
                similarity_score,
                retrieval_rank,
                now,
            ),
        )

        self.conn.commit()
        assert cursor.lastrowid is not None
        return cursor.lastrowid
    def create_tool_call(
        self,
        *,
        session_id: str,
        tool_name: str,
        input_payload: dict[str, Any] | None,
        output_payload: str,
    ) -> int:
        """Persist a tool invocation."""
        now = self._now()

        cursor = self.conn.execute(
            """
            INSERT INTO tool_calls (
                session_id,
                tool_name,
                input_payload,
                output_payload,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                session_id,
                tool_name,
                self._json_dumps(input_payload),
                output_payload,
                now,
            ),
        )

        self.conn.commit()
        assert cursor.lastrowid is not None
        return cursor.lastrowid 
        
    def create_trace(self, *, session_id: str, prompt: str, response: str, trace_data: dict[str, Any] | None = None) -> int:
        now = self._now()
        cursor = self.conn.execute(
            "INSERT INTO traces (session_id, prompt, response, trace_data, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, prompt, response, self._json_dumps(trace_data), now, now),
        )
        self.conn.commit()
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def get_trace(self, trace_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        data["trace_data"] = self._json_loads(data["trace_data"])
        return data

    def update_trace(self, trace_id: int, *, response: str | None = None, prompt: str | None = None, trace_data: dict[str, Any] | None = None) -> bool:
        now = self._now()
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [now]
        if prompt is not None:
            fields.append("prompt = ?")
            values.append(prompt)
        if response is not None:
            fields.append("response = ?")
            values.append(response)
        if trace_data is not None:
            fields.append("trace_data = ?")
            values.append(self._json_dumps(trace_data))
        values.append(trace_id)
        cursor = self.conn.execute(
            f"UPDATE traces SET {', '.join(fields)} WHERE id = ?",
            values,
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def delete_trace(self, trace_id: int) -> bool:
        cursor = self.conn.execute("DELETE FROM traces WHERE id = ?", (trace_id,))
        self.conn.commit()
        return cursor.rowcount > 0
    def _rows_to_dicts(self, rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        return [dict(row) for row in rows]

    def get_sessions(
        self,
        limit: int = 100,
        offset: int = 0,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return sessions ordered by most recent, optionally filtered by user_id."""
        if user_id is not None:
            rows = self.conn.execute(
                """
                SELECT * FROM sessions
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (user_id, limit, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM sessions
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return self._rows_to_dicts(rows)

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Return all messages for a session ordered by creation time."""
        rows = self.conn.execute(
            """
            SELECT * FROM messages
            WHERE session_id = ?
            ORDER BY created_at ASC
            """,
            (session_id,),
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_trace_by_session(self, session_id: str) -> dict[str, Any] | None:
        """Return the most recent trace recorded for a session (replay API)."""
        row = self.conn.execute(
            """
            SELECT * FROM traces
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["trace_data"] = self._json_loads(data["trace_data"])
        return data

    def get_retrievals(self, session_id: str) -> list[dict[str, Any]]:
        """Return all retrieved chunks for a session ordered by retrieval rank."""
        rows = self.conn.execute(
            """
            SELECT * FROM retrievals
            WHERE session_id = ?
            ORDER BY retrieval_rank ASC
            """,
            (session_id,),
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_tool_calls(self, session_id: str) -> list[dict[str, Any]]:
        """Return all tool invocations for a session ordered by creation time."""
        rows = self.conn.execute(
            """
            SELECT * FROM tool_calls
            WHERE session_id = ?
            ORDER BY created_at ASC
            """,
            (session_id,),
        ).fetchall()
        results = self._rows_to_dicts(rows)
        for result in results:
            result["input_payload"] = self._json_loads(result.get("input_payload"))
        return results

    def get_trust_score(self, session_id: str) -> dict[str, Any] | None:
        """Return the most recent trust score for a session."""
        row = self.conn.execute(
            """
            SELECT * FROM trust_scores
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_dashboard_metrics(self) -> dict[str, Any]:
            """Compute aggregate governance metrics for the dashboard."""
            total_sessions = self.conn.execute(
                "SELECT COUNT(*) AS c FROM sessions"
            ).fetchone()["c"]

            average_trust = self.conn.execute(
                "SELECT AVG(score) AS avg_score FROM trust_scores"
            ).fetchone()["avg_score"]

            trace_rows = self.conn.execute(
                "SELECT trace_data FROM traces WHERE trace_data IS NOT NULL"
            ).fetchall()
            latencies: list[float] = []
            weak_retrieval_count = 0
            for row in trace_rows:
                data = self._json_loads(row["trace_data"])
                if not isinstance(data, dict):
                    continue
                rag_result = data.get("rag_result")
                if not isinstance(rag_result, dict):
                    continue
                if isinstance(rag_result.get("latency_ms"), (int, float)):
                    latencies.append(float(rag_result["latency_ms"]))
                if rag_result.get("retrieval_weak") is True:
                    weak_retrieval_count += 1
            average_latency = sum(latencies) / len(latencies) if latencies else None

            knowledge_gap_count = self.conn.execute(
                "SELECT COUNT(*) AS c FROM knowledge_gaps"
            ).fetchone()["c"]

            drift_event_count = self.conn.execute(
                "SELECT COUNT(*) AS c FROM drift_events"
            ).fetchone()["c"]

            feedback_count = self.conn.execute(
                "SELECT COUNT(*) AS c FROM feedback"
            ).fetchone()["c"]

            return {
                "total_sessions": total_sessions,
                "average_trust": average_trust,
                "average_latency": average_latency,
                "weak_retrieval_count": weak_retrieval_count,
                "knowledge_gap_count": knowledge_gap_count,
                "drift_event_count": drift_event_count,
                "feedback_count": feedback_count,
            }

    def get_document_statistics(self) -> list[dict[str, Any]]:
        """Return per-document retrieval statistics."""
        rows = self.conn.execute(
            """
            SELECT
                document_name,
                COUNT(*) AS retrieval_count,
                AVG(similarity_score) AS average_similarity,
                MAX(created_at) AS last_retrieved
            FROM retrievals
            WHERE document_name IS NOT NULL
            GROUP BY document_name
            ORDER BY retrieval_count DESC
            """
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_sessions_over_time(self, days: int = 7) -> list[dict[str, Any]]:
        """Return daily session counts for the last N days."""
        from datetime import datetime, timedelta, timezone

        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        rows = self.conn.execute(
            """
            SELECT SUBSTR(created_at, 1, 10) AS date, COUNT(*) AS count
            FROM sessions
            WHERE created_at >= ?
            GROUP BY date
            ORDER BY date ASC
            """,
            (cutoff,),
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_trust_distribution(self) -> dict[str, int]:
        """Return trust score counts bucketed into standard ranges."""
        rows = self.conn.execute("SELECT score FROM trust_scores").fetchall()
        buckets = {"90-100": 0, "80-89": 0, "70-79": 0, "<70": 0}
        for row in rows:
            score = row["score"]
            if score is None:
                continue
            if score >= 90:
                buckets["90-100"] += 1
            elif score >= 80:
                buckets["80-89"] += 1
            elif score >= 70:
                buckets["70-79"] += 1
            else:
                buckets["<70"] += 1
        return buckets

    def get_similarity_trend(self) -> list[dict[str, Any]]:
        """Return average retrieval similarity grouped by day."""
        rows = self.conn.execute(
            """
            SELECT SUBSTR(created_at, 1, 10) AS date, AVG(similarity_score) AS average_similarity
            FROM retrievals
            WHERE similarity_score IS NOT NULL
            GROUP BY date
            ORDER BY date ASC
            """
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_knowledge_gaps(self) -> list[dict[str, Any]]:
        """Return all recorded knowledge gaps."""
        rows = self.conn.execute(
            "SELECT * FROM knowledge_gaps ORDER BY created_at DESC"
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_drift_events(self) -> list[dict[str, Any]]:
        """Return all recorded drift events."""
        rows = self.conn.execute(
            "SELECT * FROM drift_events ORDER BY created_at DESC"
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_feedback(self) -> list[dict[str, Any]]:
        """Return all recorded feedback entries."""
        rows = self.conn.execute(
            "SELECT * FROM feedback ORDER BY created_at DESC"
        ).fetchall()
        return self._rows_to_dicts(rows)

    def get_reports(self) -> list[dict[str, Any]]:
        """Return all generated reports."""
        rows = self.conn.execute(
            "SELECT * FROM reports ORDER BY created_at DESC"
        ).fetchall()
        return self._rows_to_dicts(rows)
    

    def close(self) -> None:
        self.conn.close()


__all__ = ["SQLiteGovernanceStore"]
