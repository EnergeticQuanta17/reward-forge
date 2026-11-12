import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.config import FORGE_DB_PATH
from forge.models import (
    ForgeRecord,
    RewardCandidate,
    GoalContractDraft,
    Usage,
    Diagnostics,
    HackingFlag,
    JudgeVerdict,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ForgeStore:
    """Thread-safe SQLite store for Reward Forge state, candidates, and evaluations."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or FORGE_DB_PATH
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("""
                CREATE TABLE IF NOT EXISTS forges (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    environment_id TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    status TEXT NOT NULL,
                    contract_json TEXT,
                    settings_json TEXT,
                    lineage_root_id TEXT,
                    prompt_version TEXT,
                    llm_model TEXT,
                    usage_json TEXT,
                    report_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """)

                conn.execute("""
                CREATE TABLE IF NOT EXISTS forge_candidates (
                    id TEXT PRIMARY KEY,
                    forge_id TEXT NOT NULL,
                    generation INT NOT NULL,
                    parent_id TEXT,
                    label TEXT NOT NULL,
                    strategy TEXT,
                    base_reward_mode TEXT,
                    terms_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    policy_id TEXT,
                    job_ids_json TEXT,
                    session_ids_json TEXT,
                    evaluation_json TEXT,
                    diagnostics_json TEXT,
                    flags_json TEXT,
                    judge_json TEXT,
                    score REAL,
                    lineage_node_id TEXT,
                    validation_errors_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """)

                conn.execute("""
                CREATE TABLE IF NOT EXISTS forge_reflections (
                    forge_id TEXT NOT NULL,
                    generation INT NOT NULL,
                    reflection_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(forge_id, generation)
                )
                """)

                conn.execute("""
                CREATE TABLE IF NOT EXISTS forge_validation (
                    forge_id TEXT PRIMARY KEY,
                    baseline_json TEXT,
                    treatment_json TEXT,
                    comparison_json TEXT,
                    created_at TEXT NOT NULL
                )
                """)

                # Schema migrations for existing databases
                for col, col_type in [
                    ("llm_provider", "TEXT DEFAULT 'anthropic'"),
                    ("current_generation", "INTEGER DEFAULT 0"),
                    ("total_generations", "INTEGER DEFAULT 1"),
                ]:
                    try:
                        conn.execute(f"ALTER TABLE forges ADD COLUMN {col} {col_type}")
                    except sqlite3.OperationalError:
                        pass

                for col, col_type in [("failure_reason", "TEXT")]:
                    try:
                        conn.execute(f"ALTER TABLE forge_candidates ADD COLUMN {col} {col_type}")
                    except sqlite3.OperationalError:
                        pass

                conn.commit()
            finally:
                conn.close()

    def create_forge(self, forge: ForgeRecord) -> ForgeRecord:
        now = utc_now()
        if not forge.created_at:
            forge.created_at = now
        forge.updated_at = now

        contract_json = json.dumps(forge.contract.model_dump()) if forge.contract else None
        settings_json = json.dumps(forge.settings) if forge.settings else None
        usage_json = json.dumps(forge.usage.model_dump()) if forge.usage else None
        report_json = json.dumps(forge.report) if forge.report else None

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO forges (
                        id, goal, environment_id, algorithm_id, preset, status,
                        contract_json, settings_json, lineage_root_id, prompt_version,
                        llm_model, llm_provider, current_generation, total_generations,
                        usage_json, report_json, error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        forge.id,
                        forge.goal,
                        forge.environment_id,
                        forge.algorithm_id,
                        forge.preset,
                        forge.status,
                        contract_json,
                        settings_json,
                        forge.lineage_root_id,
                        forge.prompt_version,
                        forge.llm_model,
                        forge.llm_provider,
                        forge.current_generation,
                        forge.total_generations,
                        usage_json,
                        report_json,
                        forge.error,
                        forge.created_at,
                        forge.updated_at,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return forge

    def update_forge(self, forge: ForgeRecord) -> ForgeRecord:
        forge.updated_at = utc_now()
        contract_json = json.dumps(forge.contract.model_dump()) if forge.contract else None
        settings_json = json.dumps(forge.settings) if forge.settings else None
        usage_json = json.dumps(forge.usage.model_dump()) if forge.usage else None
        report_json = json.dumps(forge.report) if forge.report else None

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE forges SET
                        goal = ?,
                        environment_id = ?,
                        algorithm_id = ?,
                        preset = ?,
                        status = ?,
                        contract_json = ?,
                        settings_json = ?,
                        lineage_root_id = ?,
                        prompt_version = ?,
                        llm_model = ?,
                        llm_provider = ?,
                        current_generation = ?,
                        total_generations = ?,
                        usage_json = ?,
                        report_json = ?,
                        error = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        forge.goal,
                        forge.environment_id,
                        forge.algorithm_id,
                        forge.preset,
                        forge.status,
                        contract_json,
                        settings_json,
                        forge.lineage_root_id,
                        forge.prompt_version,
                        forge.llm_model,
                        forge.llm_provider,
                        forge.current_generation,
                        forge.total_generations,
                        usage_json,
                        report_json,
                        forge.error,
                        forge.updated_at,
                        forge.id,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return forge

    def update_forge_status(self, forge_id: str, status: str, error: Optional[str] = None) -> None:
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE forges SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                    (status, error, now, forge_id),
                )
                conn.commit()
            finally:
                conn.close()

    def get_forge(self, forge_id: str, include_children: bool = True) -> Optional[ForgeRecord]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM forges WHERE id = ?", (forge_id,)).fetchone()
                if not row:
                    return None

                contract = None
                if row["contract_json"]:
                    contract = GoalContractDraft.model_validate_json(row["contract_json"])

                settings = json.loads(row["settings_json"]) if row["settings_json"] else {}
                usage = Usage.model_validate_json(row["usage_json"]) if row["usage_json"] else Usage()
                report = json.loads(row["report_json"]) if row["report_json"] else None

                row_keys = row.keys()
                llm_provider = row["llm_provider"] if "llm_provider" in row_keys and row["llm_provider"] else ("fake" if (row["llm_model"] or "") == "fake-fixture" else "anthropic")
                cur_gen = row["current_generation"] if "current_generation" in row_keys and row["current_generation"] is not None else 0
                preset_name = row["preset"] or "standard"
                from forge.config import PRESETS
                default_total_gens = PRESETS.get(preset_name, {}).get("generations", 2)
                total_gens = row["total_generations"] if "total_generations" in row_keys and row["total_generations"] is not None else default_total_gens

                record = ForgeRecord(
                    id=row["id"],
                    goal=row["goal"],
                    environment_id=row["environment_id"],
                    algorithm_id=row["algorithm_id"],
                    preset=preset_name,
                    status=row["status"],
                    contract=contract,
                    settings=settings,
                    lineage_root_id=row["lineage_root_id"],
                    prompt_version=row["prompt_version"] or "forge-v2",
                    llm_provider=llm_provider,
                    llm_model=row["llm_model"] or "",
                    current_generation=cur_gen,
                    total_generations=total_gens,
                    usage=usage,
                    report=report,
                    error=row["error"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
            finally:
                conn.close()

        if include_children:
            record.candidates = self.list_candidates(forge_id)
            record.reflections = self.get_reflections(forge_id)
            record.validation = self.get_validation(forge_id)

        return record

    def list_forges(self) -> List[Dict[str, Any]]:
        from forge.config import PRESETS
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT f.id, f.goal, f.environment_id, f.algorithm_id, f.preset, f.status, f.error, f.created_at, f.updated_at,
                           f.llm_provider, f.llm_model, f.total_generations,
                           COUNT(c.id) as candidate_count,
                           MAX(c.score) as best_score,
                           COALESCE(MAX(c.generation), 0) as current_generation
                    FROM forges f
                    LEFT JOIN forge_candidates c ON f.id = c.forge_id
                    GROUP BY f.id
                    ORDER BY f.created_at DESC
                    """
                ).fetchall()
                results = []
                for r in rows:
                    item = dict(r)
                    preset_name = item.get("preset") or "standard"
                    if not item.get("total_generations"):
                        item["total_generations"] = PRESETS.get(preset_name, {}).get("generations", 2)
                    results.append(item)
                return results
            finally:
                conn.close()

    def delete_forge(self, forge_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM forge_candidates WHERE forge_id = ?", (forge_id,))
                conn.execute("DELETE FROM forge_reflections WHERE forge_id = ?", (forge_id,))
                conn.execute("DELETE FROM forge_validation WHERE forge_id = ?", (forge_id,))
                cur = conn.execute("DELETE FROM forges WHERE id = ?", (forge_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def save_candidate(self, candidate: RewardCandidate) -> RewardCandidate:
        now = utc_now()
        if not candidate.created_at:
            candidate.created_at = now
        candidate.updated_at = now

        terms_json = json.dumps([t.model_dump() for t in candidate.terms])
        job_ids_json = json.dumps(candidate.job_ids)
        session_ids_json = json.dumps(candidate.session_ids)
        eval_json = json.dumps(candidate.evaluation) if candidate.evaluation else None
        diag_json = json.dumps(candidate.diagnostics.model_dump()) if candidate.diagnostics else None
        flags_json = json.dumps([f.model_dump() for f in candidate.flags]) if candidate.flags else None
        judge_json = json.dumps(candidate.judge.model_dump()) if candidate.judge else None
        val_errors_json = json.dumps(candidate.validation_errors)

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO forge_candidates (
                        id, forge_id, generation, parent_id, label, strategy,
                        base_reward_mode, terms_json, status, failure_reason, policy_id, job_ids_json,
                        session_ids_json, evaluation_json, diagnostics_json, flags_json,
                        judge_json, score, lineage_node_id, validation_errors_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        forge_id = excluded.forge_id,
                        generation = excluded.generation,
                        parent_id = excluded.parent_id,
                        label = excluded.label,
                        strategy = excluded.strategy,
                        base_reward_mode = excluded.base_reward_mode,
                        terms_json = excluded.terms_json,
                        status = excluded.status,
                        failure_reason = excluded.failure_reason,
                        policy_id = excluded.policy_id,
                        job_ids_json = excluded.job_ids_json,
                        session_ids_json = excluded.session_ids_json,
                        evaluation_json = excluded.evaluation_json,
                        diagnostics_json = excluded.diagnostics_json,
                        flags_json = excluded.flags_json,
                        judge_json = excluded.judge_json,
                        score = excluded.score,
                        lineage_node_id = excluded.lineage_node_id,
                        validation_errors_json = excluded.validation_errors_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        candidate.id,
                        candidate.forge_id,
                        candidate.generation,
                        candidate.parent_id,
                        candidate.label,
                        candidate.strategy,
                        candidate.base_reward_mode,
                        terms_json,
                        candidate.status,
                        candidate.failure_reason,
                        candidate.policy_id,
                        job_ids_json,
                        session_ids_json,
                        eval_json,
                        diag_json,
                        flags_json,
                        judge_json,
                        candidate.score,
                        candidate.lineage_node_id,
                        val_errors_json,
                        candidate.created_at,
                        candidate.updated_at,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return candidate

    def get_candidate(self, forge_id: str, candidate_id: str) -> Optional[RewardCandidate]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM forge_candidates WHERE forge_id = ? AND id = ?",
                    (forge_id, candidate_id),
                ).fetchone()
                if not row:
                    return None
                return self._row_to_candidate(row)
            finally:
                conn.close()

    def list_candidates(self, forge_id: str) -> List[RewardCandidate]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM forge_candidates WHERE forge_id = ? ORDER BY generation ASC, created_at ASC",
                    (forge_id,),
                ).fetchall()
                return [self._row_to_candidate(r) for r in rows]
            finally:
                conn.close()

    def _row_to_candidate(self, row: sqlite3.Row) -> RewardCandidate:
        terms_data = json.loads(row["terms_json"])
        evaluation = json.loads(row["evaluation_json"]) if row["evaluation_json"] else None
        diagnostics = Diagnostics.model_validate_json(row["diagnostics_json"]) if row["diagnostics_json"] else None
        flags = [HackingFlag.model_validate(f) for f in json.loads(row["flags_json"])] if row["flags_json"] else []
        judge = JudgeVerdict.model_validate_json(row["judge_json"]) if row["judge_json"] else None
        val_errors = json.loads(row["validation_errors_json"]) if row["validation_errors_json"] else []

        row_keys = row.keys()
        failure_reason = row["failure_reason"] if "failure_reason" in row_keys else None

        return RewardCandidate(
            id=row["id"],
            forge_id=row["forge_id"],
            generation=row["generation"],
            parent_id=row["parent_id"],
            label=row["label"],
            strategy=row["strategy"] or "",
            base_reward_mode=row["base_reward_mode"] or "replace",
            terms=terms_data,
            status=row["status"],
            failure_reason=failure_reason,
            policy_id=row["policy_id"],
            job_ids=json.loads(row["job_ids_json"]) if row["job_ids_json"] else [],
            session_ids=json.loads(row["session_ids_json"]) if row["session_ids_json"] else [],
            evaluation=evaluation,
            diagnostics=diagnostics,
            flags=flags,
            judge=judge,
            score=row["score"],
            lineage_node_id=row["lineage_node_id"],
            validation_errors=val_errors,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def save_reflection(self, forge_id: str, generation: int, reflection: Dict[str, Any]) -> None:
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO forge_reflections (forge_id, generation, reflection_json, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(forge_id, generation) DO UPDATE SET
                        reflection_json = excluded.reflection_json
                    """,
                    (forge_id, generation, json.dumps(reflection), now),
                )
                conn.commit()
            finally:
                conn.close()

    def get_reflections(self, forge_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT generation, reflection_json, created_at FROM forge_reflections WHERE forge_id = ? ORDER BY generation ASC",
                    (forge_id,),
                ).fetchall()
                results = []
                for r in rows:
                    refl = json.loads(r["reflection_json"])
                    refl["generation"] = r["generation"]
                    refl["created_at"] = r["created_at"]
                    results.append(refl)
                return results
            finally:
                conn.close()

    def save_validation(
        self,
        forge_id: str,
        baseline: Dict[str, Any],
        treatment: Dict[str, Any],
        comparison: Dict[str, Any],
    ) -> None:
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO forge_validation (forge_id, baseline_json, treatment_json, comparison_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(forge_id) DO UPDATE SET
                        baseline_json = excluded.baseline_json,
                        treatment_json = excluded.treatment_json,
                        comparison_json = excluded.comparison_json
                    """,
                    (
                        forge_id,
                        json.dumps(baseline),
                        json.dumps(treatment),
                        json.dumps(comparison),
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def get_validation(self, forge_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM forge_validation WHERE forge_id = ?",
                    (forge_id,),
                ).fetchone()
                if not row:
                    return None
                return {
                    "baseline": json.loads(row["baseline_json"]) if row["baseline_json"] else None,
                    "treatment": json.loads(row["treatment_json"]) if row["treatment_json"] else None,
                    "comparison": json.loads(row["comparison_json"]) if row["comparison_json"] else None,
                    "created_at": row["created_at"],
                }
            finally:
                conn.close()

    def delete_forge(self, forge_id: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM forges WHERE id = ?", (forge_id,))
                conn.execute("DELETE FROM forge_candidates WHERE forge_id = ?", (forge_id,))
                conn.execute("DELETE FROM forge_reflections WHERE forge_id = ?", (forge_id,))
                conn.execute("DELETE FROM forge_validation WHERE forge_id = ?", (forge_id,))
                conn.commit()
            finally:
                conn.close()


_forge_store: Optional[ForgeStore] = None


def get_forge_store(db_path: Optional[str] = None) -> ForgeStore:
    global _forge_store
    if _forge_store is None or (db_path and _forge_store.db_path != db_path):
        _forge_store = ForgeStore(db_path)
    return _forge_store
