"""Thread-safe SQLite persistence for evidence-bound policy artifacts."""

import json
import os
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from core.config import POLICY_DB_PATH


class DuplicatePolicyError(ValueError):
    """Raised when a policy slug already owns the requested first revision."""


class PolicyStore:
    """Persist whole validated policy documents behind a small stable interface."""

    def __init__(self, db_path: str = POLICY_DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        with self._lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS policy_artifacts (
                        artifact_id TEXT PRIMARY KEY,
                        slug TEXT UNIQUE NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS policy_evaluations (
                        evaluation_id TEXT PRIMARY KEY,
                        artifact_id TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (artifact_id) REFERENCES policy_artifacts(artifact_id)
                    )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_policy_evaluations_artifact ON policy_evaluations(artifact_id, created_at DESC)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_policy_artifacts_updated_at ON policy_artifacts(updated_at DESC)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_policy_artifacts_environment ON policy_artifacts(json_extract(payload, '$.environment.id'))"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_policy_artifacts_verification ON policy_artifacts(json_extract(payload, '$.verification_status'))"
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS policy_candidates (
                        candidate_id TEXT PRIMARY KEY,
                        request_key TEXT UNIQUE NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_policy_candidates_status ON policy_candidates(json_extract(payload, '$.status'))"
                )
                connection.commit()
            finally:
                connection.close()

    def create(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        with self._lock:
            connection = self._connect()
            try:
                connection.execute(
                    "INSERT INTO policy_artifacts (artifact_id, slug, payload, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (payload["id"], payload["slug"], encoded, payload["created_at"], payload["updated_at"]),
                )
                connection.commit()
            except sqlite3.IntegrityError as error:
                raise DuplicatePolicyError(f"Policy '{payload['slug']}' already exists") from error
            finally:
                connection.close()
        return payload

    def get(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                row = connection.execute(
                    "SELECT payload FROM policy_artifacts WHERE artifact_id = ?", (artifact_id,)
                ).fetchone()
                return json.loads(row["payload"]) if row else None
            finally:
                connection.close()

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                rows = connection.execute(
                    "SELECT payload FROM policy_artifacts ORDER BY updated_at DESC"
                ).fetchall()
                return [json.loads(row["payload"]) for row in rows]
            finally:
                connection.close()

    def search_policies(
        self, *, query: str = "", environment: str = "", verification: str = "",
        sort: str = "recent", limit: int = 24, offset: int = 0,
        family: str = "",
        latest_per_skill: bool = False,
    ) -> tuple[List[Dict[str, Any]], int]:
        """Return one registry page and the count matching its filters."""
        clauses = []
        params: List[Any] = []
        if latest_per_skill:
            clauses.append("""NOT EXISTS (
                SELECT 1 FROM policy_artifacts newer
                WHERE json_extract(newer.payload, '$.skill_id') = json_extract(policy_artifacts.payload, '$.skill_id')
                AND (newer.created_at > policy_artifacts.created_at OR
                     (newer.created_at = policy_artifacts.created_at AND newer.artifact_id > policy_artifacts.artifact_id))
            )""")
        environment_id = "coalesce(json_extract(payload, '$.environment.id'), '')"
        if family == "humanoid":
            clauses.append(environment_id + " LIKE 'Humanoid%'")
        elif family == "microduck":
            clauses.append(environment_id + " LIKE 'Microduck%'")
        elif family == "baseline":
            clauses.extend([environment_id + " NOT LIKE 'Humanoid%'", environment_id + " NOT LIKE 'Microduck%'"])
        if query.strip():
            fields = ["name", "task_summary", "slug", "environment.id", "algorithm.id"]
            expression = " || ' ' || ".join(
                f"coalesce(json_extract(payload, '$.{field}'), '')" for field in fields
            )
            clauses.append(f"instr(lower({expression}), ?) > 0")
            params.append(query.strip().lower())
        if environment:
            clauses.append("json_extract(payload, '$.environment.id') = ?")
            params.append(environment)
        if verification:
            clauses.append("json_extract(payload, '$.verification_status') = ?")
            params.append(verification)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        order = {
            "recent": "updated_at DESC, artifact_id DESC",
            "name": "lower(json_extract(payload, '$.name')) ASC, artifact_id ASC",
            "performance": "json_extract(payload, '$.latest_revision.evaluation.estimate') IS NULL, CAST(json_extract(payload, '$.latest_revision.evaluation.estimate') AS REAL) DESC, artifact_id ASC",
        }[sort]
        with self._lock:
            connection = self._connect()
            try:
                total = connection.execute("SELECT COUNT(*) FROM policy_artifacts" + where, params).fetchone()[0]
                rows = connection.execute(
                    "SELECT payload FROM policy_artifacts" + where + " ORDER BY " + order + " LIMIT ? OFFSET ?",
                    [*params, limit, offset],
                ).fetchall()
                return [json.loads(row["payload"]) for row in rows], total
            finally:
                connection.close()

    def list_environments(self) -> List[str]:
        with self._lock:
            connection = self._connect()
            try:
                rows = connection.execute(
                    "SELECT DISTINCT json_extract(payload, '$.environment.id') AS environment "
                    "FROM policy_artifacts WHERE environment IS NOT NULL ORDER BY environment"
                ).fetchall()
                return [row["environment"] for row in rows]
            finally:
                connection.close()

    def create_evaluation(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        with self._lock:
            connection = self._connect()
            try:
                connection.execute(
                    "INSERT INTO policy_evaluations (evaluation_id, artifact_id, payload, created_at) VALUES (?, ?, ?, ?)",
                    (payload["id"], payload["artifact_id"], encoded, payload["evaluated_at"]),
                )
                connection.commit()
            finally:
                connection.close()
        return payload

    def list_evaluations(self, artifact_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                rows = connection.execute(
                    "SELECT payload FROM policy_evaluations WHERE artifact_id = ? ORDER BY created_at DESC",
                    (artifact_id,),
                ).fetchall()
                return [json.loads(row["payload"]) for row in rows]
            finally:
                connection.close()

    def create_candidate(self, payload: Dict[str, Any]) -> tuple[Dict[str, Any], bool]:
        """Insert one candidate per request key; return the existing record on replay."""
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        with self._lock:
            connection = self._connect()
            try:
                connection.execute(
                    "INSERT INTO policy_candidates (candidate_id, request_key, payload, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (payload["id"], payload["request_key"], encoded, payload["created_at"], payload["updated_at"]),
                )
                connection.commit()
                return payload, True
            except sqlite3.IntegrityError:
                row = connection.execute(
                    "SELECT payload FROM policy_candidates WHERE request_key = ?", (payload["request_key"],)
                ).fetchone()
                if row is None:
                    raise
                return json.loads(row["payload"]), False
            finally:
                connection.close()

    def update_candidate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        with self._lock:
            connection = self._connect()
            try:
                cursor = connection.execute(
                    "UPDATE policy_candidates SET payload = ?, updated_at = ? WHERE candidate_id = ?",
                    (encoded, payload["updated_at"], payload["id"]),
                )
                if cursor.rowcount == 0:
                    raise KeyError(payload["id"])
                connection.commit()
            finally:
                connection.close()
        return payload

    def get_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                row = connection.execute(
                    "SELECT payload FROM policy_candidates WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()
                return json.loads(row["payload"]) if row else None
            finally:
                connection.close()

    def get_candidate_by_request_key(self, request_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                row = connection.execute(
                    "SELECT payload FROM policy_candidates WHERE request_key = ?", (request_key,)
                ).fetchone()
                return json.loads(row["payload"]) if row else None
            finally:
                connection.close()

    def search_candidates(
        self, *, query: str = "", status: str = "", limit: int = 24, offset: int = 0,
    ) -> tuple[List[Dict[str, Any]], int]:
        clauses = []
        params: List[Any] = []
        if query.strip():
            fields = ["id", "run_id", "source.environment_id", "source.algorithm_name"]
            expression = " || ' ' || ".join(
                f"coalesce(json_extract(payload, '$.{field}'), '')" for field in fields
            )
            clauses.append(f"instr(lower({expression}), ?) > 0")
            params.append(query.strip().lower())
        if status:
            clauses.append("json_extract(payload, '$.status') = ?")
            params.append(status)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._lock:
            connection = self._connect()
            try:
                total = connection.execute("SELECT COUNT(*) FROM policy_candidates" + where, params).fetchone()[0]
                rows = connection.execute(
                    "SELECT payload FROM policy_candidates" + where + " ORDER BY updated_at DESC, candidate_id DESC LIMIT ? OFFSET ?",
                    [*params, limit, offset],
                ).fetchall()
                return [json.loads(row["payload"]) for row in rows], total
            finally:
                connection.close()


_policy_store: Optional[PolicyStore] = None
_singleton_lock = threading.Lock()


def get_policy_store() -> PolicyStore:
    global _policy_store
    if _policy_store is None:
        with _singleton_lock:
            if _policy_store is None:
                _policy_store = PolicyStore()
    return _policy_store
