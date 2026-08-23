"""SQLite-backed store for training session summaries.

This is a *lightweight* durable record of every training session that survives
both backend restarts and active-session eviction (garbage collection). It
deliberately stores only the metadata + a small metrics snapshot required to
render the Past Experiments list and a read-only metrics view — it is NOT a
full metric time-series store.

Design notes:
- Single table ``sessions`` keyed by ``session_id``.
- ``metrics_snapshot`` is a JSON blob containing the episode reward/loss arrays
  needed by the frontend PerformanceCharts component (read-only rendering).
- SQLite is used (not Redis) per the project decision to keep Redis as a pure
  ID set and avoid expanding its usage for this feature.
"""

import json
import logging
import os
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

from core.config import SESSION_DB_PATH

logger = logging.getLogger(__name__)


def _parse_dt(value: Optional[str]) -> Optional[str]:
    """Normalize datetime values to ISO-8601 strings (or None)."""
    if not value:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return value


class SessionStore:
    """Thread-safe SQLite store of session summaries."""

    def __init__(self, db_path: str = SESSION_DB_PATH):
        self.db_path = db_path
        # Serialize all DB access — SQLite handles are not safe to share across
        # threads without care, and training threads will write here.
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id        TEXT PRIMARY KEY,
                        name              TEXT,
                        environment_id    TEXT,
                        algorithm_name    TEXT,
                        status            TEXT,
                        created_at        TEXT,
                        started_at       TEXT,
                        completed_at      TEXT,
                        total_timesteps    INTEGER,
                        current_timestep   INTEGER,
                        max_episodes      INTEGER,
                        episodes_completed INTEGER,
                        final_reward      REAL,
                        final_success_rate REAL,
                        duration_seconds  REAL,
                        error_message     TEXT,
                        hyperparameters  TEXT,
                        metrics_snapshot  TEXT,
                        updated_at        TEXT
                    )
                    """
                )
                try:
                    conn.execute("ALTER TABLE sessions ADD COLUMN name TEXT")
                except sqlite3.OperationalError:
                    pass
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON sessions(created_at DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status)"
                )
                conn.commit()
            finally:
                conn.close()
        logger.info(f"SessionStore initialized at {self.db_path}")

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for key in ("hyperparameters", "metrics_snapshot"):
            if d.get(key):
                try:
                    d[key] = json.loads(d[key])
                except (json.JSONDecodeError, TypeError):
                    d[key] = None
            else:
                d[key] = None
        return d

    def upsert(
        self,
        session_id: str,
        name: Optional[str] = None,
        environment_id: Optional[str] = None,
        algorithm_name: Optional[str] = None,
        status: Optional[str] = None,
        created_at: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        total_timesteps: Optional[int] = None,
        current_timestep: Optional[int] = None,
        max_episodes: Optional[int] = None,
        episodes_completed: Optional[int] = None,
        final_reward: Optional[float] = None,
        final_success_rate: Optional[float] = None,
        duration_seconds: Optional[float] = None,
        error_message: Optional[str] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        metrics_snapshot: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Insert or update a session summary row.

        Only fields that are provided (not None) are written; existing values
        for omitted fields are preserved.
        """
        fields: Dict[str, Any] = {
            "session_id": session_id,
            "name": name,
            "environment_id": environment_id,
            "algorithm_name": algorithm_name,
            "status": status,
            "created_at": _parse_dt(created_at),
            "started_at": _parse_dt(started_at),
            "completed_at": _parse_dt(completed_at),
            "total_timesteps": total_timesteps,
            "current_timestep": current_timestep,
            "max_episodes": max_episodes,
            "episodes_completed": episodes_completed,
            "final_reward": final_reward,
            "final_success_rate": final_success_rate,
            "duration_seconds": duration_seconds,
            "error_message": error_message,
            "hyperparameters": json.dumps(hyperparameters) if hyperparameters is not None else None,
            "metrics_snapshot": json.dumps(metrics_snapshot) if metrics_snapshot is not None else None,
            "updated_at": datetime.utcnow().isoformat(),
        }

        # Build an UPSERT that only overwrites provided columns.
        columns = [k for k, v in fields.items() if v is not None and k != "session_id"]
        if not columns:
            columns = ["updated_at"]
            fields["updated_at"] = datetime.utcnow().isoformat()

        col_sql = ", ".join(f"{c}=excluded.{c}" for c in columns)
        all_cols = ["session_id"] + columns
        placeholders = ", ".join(["?"] * len(all_cols))
        values = [fields[c] for c in all_cols]

        sql = (
            f"INSERT INTO sessions ({', '.join(all_cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(session_id) DO UPDATE SET {col_sql}"
        )

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(sql, values)
                conn.commit()
            except sqlite3.Error as e:
                logger.error(f"SessionStore upsert failed for {session_id}: {e}")
            finally:
                conn.close()

    def update_name(self, session_id: str, name: str) -> bool:
        """Update session custom name."""
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    "UPDATE sessions SET name = ?, updated_at = ? WHERE session_id = ?",
                    (name, datetime.utcnow().isoformat(), session_id),
                )
                conn.commit()
                return cursor.rowcount > 0
            except sqlite3.Error as e:
                logger.error(f"SessionStore update_name failed for {session_id}: {e}")
                return False
            finally:
                conn.close()

    def delete(self, session_id: str) -> bool:
        """Delete a session by session_id."""
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    "DELETE FROM sessions WHERE session_id = ?", (session_id,)
                )
                conn.commit()
                return cursor.rowcount > 0
            except sqlite3.Error as e:
                logger.error(f"SessionStore delete failed for {session_id}: {e}")
                return False
            finally:
                conn.close()

    def update_terminal(
        self,
        session_id: str,
        status: str,
        completed_at: Optional[str] = None,
        episodes_completed: Optional[int] = None,
        final_reward: Optional[float] = None,
        final_success_rate: Optional[float] = None,
        duration_seconds: Optional[float] = None,
        error_message: Optional[str] = None,
        metrics_snapshot: Optional[Dict[str, Any]] = None,
        current_timestep: Optional[int] = None,
    ) -> None:
        """Record a session's transition to a terminal state."""
        self.upsert(
            session_id=session_id,
            status=status,
            completed_at=completed_at or datetime.utcnow().isoformat(),
            episodes_completed=episodes_completed,
            final_reward=final_reward,
            final_success_rate=final_success_rate,
            duration_seconds=duration_seconds,
            error_message=error_message,
            metrics_snapshot=metrics_snapshot,
            current_timestep=current_timestep,
        )

    def get(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return a single session summary, or None if not persisted."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                return self._row_to_dict(row) if row else None
            except sqlite3.Error as e:
                logger.error(f"SessionStore get failed for {session_id}: {e}")
                return None
            finally:
                conn.close()

    def list(self, exclude_ids: Optional[set] = None) -> List[Dict[str, Any]]:
        """List all persisted session summaries, most recent first.

        ``exclude_ids`` lets the caller omit sessions that are still live in
        the in-memory active_sessions dict (so they aren't double-counted).
        """
        exclude_ids = exclude_ids or set()
        rows: List[Dict[str, Any]] = []
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    "SELECT * FROM sessions ORDER BY created_at DESC, updated_at DESC"
                )
                for row in cursor:
                    d = self._row_to_dict(row)
                    if d.get("session_id") in exclude_ids:
                        continue
                    rows.append(d)
            except sqlite3.Error as e:
                logger.error(f"SessionStore list failed: {e}")
            finally:
                conn.close()
        return rows


# --- Module-level singleton accessor -------------------------------------------------

_session_store: Optional[SessionStore] = None
_singleton_lock = threading.Lock()


def get_session_store() -> SessionStore:
    """Return the process-wide SessionStore singleton."""
    global _session_store
    if _session_store is None:
        with _singleton_lock:
            if _session_store is None:
                _session_store = SessionStore()
    return _session_store

