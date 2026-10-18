"""Durable experiment lineage and controlled-ablation persistence."""

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.config import LINEAGE_DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_hash(config: Dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"cfg_{hashlib.sha256(encoded).hexdigest()[:12]}"


def config_diff(before: Any, after: Any, prefix: str = "") -> List[Dict[str, Any]]:
    if isinstance(before, dict) and isinstance(after, dict):
        changes: List[Dict[str, Any]] = []
        for key in sorted(set(before) | set(after)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in before:
                changes.append({"path": path, "before": None, "after": after[key]})
            elif key not in after:
                changes.append({"path": path, "before": before[key], "after": None})
            else:
                changes.extend(config_diff(before[key], after[key], path))
        return changes
    if before != after:
        return [{"path": prefix, "before": before, "after": after}]
    return []


def value_at_path(config: Dict[str, Any], path: str) -> Any:
    current: Any = config
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ValueError(f"Parameter path '{path}' does not exist in the baseline configuration.")
        current = current[part]
    return current


def with_value_at_path(config: Dict[str, Any], path: str, value: Any) -> Dict[str, Any]:
    result = deepcopy(config)
    current: Any = result
    parts = path.split(".")
    value_at_path(result, path)
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value
    return result


class LineageStore:
    def __init__(self, db_path: str = LINEAGE_DB_PATH):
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
                    """CREATE TABLE IF NOT EXISTS lineage_nodes (
                        node_id TEXT PRIMARY KEY,
                        parent_id TEXT,
                        root_id TEXT NOT NULL,
                        session_id TEXT,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )"""
                )
                connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_lineage_session ON lineage_nodes(session_id) WHERE session_id IS NOT NULL")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_lineage_parent ON lineage_nodes(parent_id)")
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS ablation_studies (
                        study_id TEXT PRIMARY KEY,
                        baseline_node_id TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS projects (
                        project_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS project_roots (
                        root_id TEXT PRIMARY KEY,
                        project_id TEXT NOT NULL
                    )"""
                )
                connection.execute("CREATE INDEX IF NOT EXISTS idx_project_roots_project ON project_roots(project_id)")
                connection.commit()
            finally:
                connection.close()

    @staticmethod
    def _node_id() -> str:
        return f"lin_{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _study_id() -> str:
        return f"abl_{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _encode(payload: Dict[str, Any]) -> str:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def _insert_node(self, connection: sqlite3.Connection, node: Dict[str, Any]) -> None:
        connection.execute(
            "INSERT INTO lineage_nodes (node_id, parent_id, root_id, session_id, payload, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (node["id"], node.get("parent_id"), node["root_id"], node.get("session_id"), self._encode(node), node["created_at"], node["updated_at"]),
        )

    def create_root(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        node_id = self._node_id()
        now = utc_now()
        node = {
            "id": node_id,
            "parent_id": None,
            "root_id": node_id,
            "relation": "root",
            "legacy": False,
            "change_set": [],
            "config_hash": canonical_hash(payload["config_snapshot"]),
            "created_at": now,
            "updated_at": now,
            **payload,
        }
        with self._lock:
            connection = self._connect()
            try:
                self._insert_node(connection, node)
                connection.commit()
            finally:
                connection.close()
        return node

    def materialize_legacy(self, projected_node: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a read-only legacy projection before it gains descendants."""
        node = deepcopy(projected_node)
        node["legacy"] = False
        node["updated_at"] = utc_now()
        with self._lock:
            connection = self._connect()
            try:
                existing = connection.execute(
                    "SELECT payload FROM lineage_nodes WHERE node_id = ? OR session_id = ?",
                    (node["id"], node.get("session_id")),
                ).fetchone()
                if existing:
                    return json.loads(existing["payload"])
                self._insert_node(connection, node)
                connection.commit()
            finally:
                connection.close()
        return node

    def create_branch(self, parent_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        parent = self.get(parent_id)
        if parent is None:
            raise KeyError(parent_id)
        changes = config_diff(parent["config_snapshot"], payload["config_snapshot"])
        if not changes:
            raise ValueError("A branch must change at least one configuration field.")
        node_id = self._node_id()
        now = utc_now()
        node = {
            "id": node_id,
            "parent_id": parent_id,
            "root_id": parent["root_id"],
            "relation": "fork",
            "legacy": False,
            "session_id": None,
            "source_policy_id": parent.get("source_policy_id"),
            "environment_id": parent["environment_id"],
            "algorithm_id": parent["algorithm_id"],
            "status": "draft",
            "evaluation": None,
            "change_set": changes,
            "config_hash": canonical_hash(payload["config_snapshot"]),
            "created_at": now,
            "updated_at": now,
            **payload,
        }
        with self._lock:
            connection = self._connect()
            try:
                self._insert_node(connection, node)
                connection.commit()
            finally:
                connection.close()
        return node

    def create_ablation(self, request: Dict[str, Any]) -> Dict[str, Any]:
        baseline = self.get(request["baseline_node_id"])
        if baseline is None:
            raise KeyError(request["baseline_node_id"])
        values = request["values"]
        encoded_values = [json.dumps(value, sort_keys=True) for value in values]
        if len(set(encoded_values)) != len(values):
            raise ValueError("Ablation values must be unique.")
        baseline_value = value_at_path(baseline["config_snapshot"], request["parameter_path"])
        if any(value == baseline_value for value in values):
            raise ValueError("Ablation variants must differ from the baseline value; the baseline node already represents the control.")

        study_id = self._study_id()
        now = utc_now()
        variants: List[Dict[str, Any]] = []
        for variant_index, value in enumerate(values):
            config = with_value_at_path(baseline["config_snapshot"], request["parameter_path"], value)
            changes = config_diff(baseline["config_snapshot"], config)
            node_id = self._node_id()
            variants.append({
                "id": node_id,
                "parent_id": baseline["id"],
                "root_id": baseline["root_id"],
                "relation": "ablation",
                "legacy": False,
                "session_id": None,
                "source_policy_id": baseline.get("source_policy_id"),
                "ablation_study_id": study_id,
                "variant_index": variant_index,
                "name": f"{request['name']} · {request['parameter_path'].split('.')[-1]}={value}",
                "hypothesis": request["hypothesis"],
                "environment_id": baseline["environment_id"],
                "algorithm_id": baseline["algorithm_id"],
                "config_snapshot": config,
                "config_hash": canonical_hash(config),
                "change_set": changes,
                "status": "draft",
                "evaluation": None,
                "created_at": now,
                "updated_at": now,
            })
        study = {
            "id": study_id,
            "name": request["name"],
            "hypothesis": request["hypothesis"],
            "baseline_node_id": baseline["id"],
            "root_id": baseline["root_id"],
            "parameter_path": request["parameter_path"],
            "values": values,
            "fixed_controls": ["environment", "algorithm", "training budget", "reward contract", "evaluation seeds", "success gate"],
            "variant_node_ids": [variant["id"] for variant in variants],
            "created_at": now,
        }
        with self._lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN")
                for variant in variants:
                    self._insert_node(connection, variant)
                connection.execute(
                    "INSERT INTO ablation_studies (study_id, baseline_node_id, payload, created_at) VALUES (?, ?, ?, ?)",
                    (study_id, baseline["id"], self._encode(study), now),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()
        return study

    def get(self, node_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                row = connection.execute("SELECT payload FROM lineage_nodes WHERE node_id = ?", (node_id,)).fetchone()
                return json.loads(row["payload"]) if row else None
            finally:
                connection.close()

    def attach_session(self, node_id: str, session_id: str, status: str) -> Dict[str, Any]:
        node = self.get(node_id)
        if node is None:
            raise KeyError(node_id)
        node["session_id"] = session_id
        node["status"] = status
        node["updated_at"] = utc_now()
        with self._lock:
            connection = self._connect()
            try:
                connection.execute(
                    "UPDATE lineage_nodes SET session_id = ?, payload = ?, updated_at = ? WHERE node_id = ?",
                    (session_id, self._encode(node), node["updated_at"], node_id),
                )
                connection.commit()
            finally:
                connection.close()
        return node

    def list_nodes(self) -> List[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                rows = connection.execute("SELECT payload FROM lineage_nodes ORDER BY created_at, node_id").fetchall()
                nodes = [json.loads(row["payload"]) for row in rows]
            finally:
                connection.close()
        by_id = {node["id"]: node for node in nodes}

        def depth(node: Dict[str, Any]) -> int:
            result = 0
            current = node
            seen = set()
            while current.get("parent_id") in by_id and current["parent_id"] not in seen:
                seen.add(current["parent_id"])
                result += 1
                current = by_id[current["parent_id"]]
            return result

        return sorted(nodes, key=lambda node: (depth(node), node["created_at"], node.get("variant_index", 10_000), node["id"]))

    def create_project(self, name: str, description: str) -> Dict[str, Any]:
        now = utc_now()
        project_id = f"prj_{uuid.uuid4().hex[:12]}"
        with self._lock:
            connection = self._connect()
            try:
                connection.execute(
                    "INSERT INTO projects (project_id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (project_id, name, description, now, now),
                )
                connection.commit()
            finally:
                connection.close()
        return {"id": project_id, "name": name, "description": description, "root_ids": [], "created_at": now, "updated_at": now}

    def list_projects(self) -> List[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                projects = connection.execute("SELECT * FROM projects ORDER BY created_at DESC, project_id").fetchall()
                assignments = connection.execute("SELECT project_id, root_id FROM project_roots ORDER BY root_id").fetchall()
            finally:
                connection.close()
        roots_by_project: Dict[str, List[str]] = {}
        for row in assignments:
            roots_by_project.setdefault(row["project_id"], []).append(row["root_id"])
        return [
            {"id": row["project_id"], "name": row["name"], "description": row["description"],
             "root_ids": roots_by_project.get(row["project_id"], []),
             "created_at": row["created_at"], "updated_at": row["updated_at"]}
            for row in projects
        ]

    def assign_root(self, project_id: str, root_id: str) -> Dict[str, Any]:
        with self._lock:
            connection = self._connect()
            try:
                project = connection.execute("SELECT project_id FROM projects WHERE project_id = ?", (project_id,)).fetchone()
                if project is None:
                    raise KeyError(project_id)
                row = connection.execute("SELECT payload FROM lineage_nodes WHERE node_id = ?", (root_id,)).fetchone()
                if row is None or json.loads(row["payload"]).get("parent_id") is not None:
                    raise KeyError(root_id)
                connection.execute(
                    "INSERT INTO project_roots (root_id, project_id) VALUES (?, ?) ON CONFLICT(root_id) DO UPDATE SET project_id = excluded.project_id",
                    (root_id, project_id),
                )
                connection.execute("UPDATE projects SET updated_at = ? WHERE project_id = ?", (utc_now(), project_id))
                connection.commit()
            finally:
                connection.close()
        return next(project for project in self.list_projects() if project["id"] == project_id)

    def list_studies(self) -> List[Dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            try:
                rows = connection.execute("SELECT payload FROM ablation_studies ORDER BY created_at, study_id").fetchall()
                return [json.loads(row["payload"]) for row in rows]
            finally:
                connection.close()


_lineage_store: Optional[LineageStore] = None
_singleton_lock = threading.Lock()


def get_lineage_store() -> LineageStore:
    global _lineage_store
    if _lineage_store is None:
        with _singleton_lock:
            if _lineage_store is None:
                _lineage_store = LineageStore()
    return _lineage_store
