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
    AgentTask,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")



def _validation_summary(baseline_json: Optional[str], treatment_json: Optional[str], comparison_json: Optional[str]) -> Dict[str, Any]:
    """Validated (multi-seed retrain) numbers for run-list cards; all None when validation hasn't run."""
    def _load(raw: Optional[str]) -> Dict[str, Any]:
        try:
            data = json.loads(raw) if raw else None
        except (TypeError, ValueError):
            data = None
        return data if isinstance(data, dict) else {}

    base, treat, comp = _load(baseline_json), _load(treatment_json), _load(comparison_json)
    seeds = comp.get("paired_training_seeds") or len(treat.get("per_training_seed") or []) or None
    return {
        "validated_score": treat.get("estimate"),
        "baseline_score": base.get("estimate"),
        "validation_seeds": seeds,
        "claim_ready": bool(comp.get("claim_ready")) if comp else None,
        # Which arm `baseline_score` is: rows saved before baseline arms existed hold the untargeted default.
        "baseline_arm": (comp.get("primary_arm") or "default") if comp else None,
        "baseline_is_reference": (bool(comp.get("primary_is_reference")) if comp.get("arms") else True) if comp else None,
    }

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
                # Added later (extra baseline arms); old databases get the column on first open.
                cols = [r[1] for r in conn.execute("PRAGMA table_info(forge_validation)").fetchall()]
                if "baselines_json" not in cols:
                    conn.execute("ALTER TABLE forge_validation ADD COLUMN baselines_json TEXT")

                conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    id TEXT PRIMARY KEY,
                    forge_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    json_schema TEXT NOT NULL,
                    image_paths_json TEXT,
                    result_json TEXT,
                    error TEXT,
                    attempts INT DEFAULT 0,
                    created_at TEXT NOT NULL,
                    claimed_at TEXT,
                    completed_at TEXT,
                    claimed_by TEXT
                )
                """)

                conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_heartbeats (
                    client_name TEXT PRIMARY KEY,
                    client_version TEXT,
                    last_seen TEXT NOT NULL
                )
                """)

                # Schema migrations for existing databases
                for col, col_type in [
                    ("llm_provider", "TEXT DEFAULT 'anthropic'"),
                    ("current_generation", "INTEGER DEFAULT 0"),
                    ("total_generations", "INTEGER DEFAULT 1"),
                    ("engine", "TEXT DEFAULT 'agent'"),
                    ("model_self_reported", "INTEGER DEFAULT 0"),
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

                self._backfill_provenance(conn)
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _backfill_provenance(conn: sqlite3.Connection) -> None:
        """Repair engine/provider columns written by older migrations (idempotent).

        - Offline fixture runs are recognised by llm_model='fake-fixture' / llm_provider='fake', or, for
          pre-engine rows mislabelled 'anthropic', by the FakeProvider's fixed per-call usage signature
          (150 prompt / 120 completion tokens) together with a fixture contract interpretation.
        - Fake runs never called an LLM, so their usage is reset to zero.
        - Remaining rows get engine derived from llm_provider.
        """
        try:
            rows = conn.execute(
                "SELECT id, engine, llm_provider, llm_model, usage_json, contract_json FROM forges"
            ).fetchall()
        except sqlite3.OperationalError:
            return
        fixture_interpretations = set()
        try:
            from pathlib import Path
            fx = json.loads((Path(__file__).resolve().parent.parent / "forge" / "fixtures" / "fake_responses.json").read_text())
            fixture_interpretations = {v["contract"]["interpretation"] for v in fx.values() if "contract" in v}
        except Exception:
            pass

        zero_usage = json.dumps({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0})
        for r in rows:
            fid, engine, provider, model = r[0], r[1], r[2], r[3]
            try:
                usage = json.loads(r[4]) if r[4] else {}
            except Exception:
                usage = {}
            try:
                interp = (json.loads(r[5]) or {}).get("interpretation") if r[5] else None
            except Exception:
                interp = None
            pt, ct = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
            fake_signature = pt > 0 and pt % 150 == 0 and ct % 120 == 0 and pt // 150 == ct // 120
            is_fake = provider == "fake" or model == "fake-fixture" or (
                provider == "anthropic" and fake_signature and interp in fixture_interpretations
            )
            if is_fake:
                if (engine, provider, model) != ("fake", "fake", "fake-fixture") or usage.get("cost_usd"):
                    conn.execute(
                        "UPDATE forges SET engine='fake', llm_provider='fake', llm_model='fake-fixture', usage_json=? WHERE id=?",
                        (zero_usage, fid),
                    )
            elif provider == "mcp-agent" and engine != "agent":
                conn.execute("UPDATE forges SET engine='agent' WHERE id=?", (fid,))
            elif provider == "anthropic" and engine != "anthropic":
                conn.execute("UPDATE forges SET engine='anthropic' WHERE id=?", (fid,))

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
                        engine, model_self_reported,
                        usage_json, report_json, error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        forge.engine,
                        1 if forge.model_self_reported else 0,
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
                        engine = ?,
                        model_self_reported = ?,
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
                        forge.engine,
                        1 if forge.model_self_reported else 0,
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
                if status == "cancelled":
                    conn.execute(
                        "UPDATE agent_tasks SET status = 'cancelled' WHERE forge_id = ? AND status IN ('pending', 'claimed')",
                        (forge_id,),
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
                engine = row["engine"] if "engine" in row_keys and row["engine"] else ("fake" if (row["llm_model"] or "") == "fake-fixture" else ("anthropic" if (row["llm_provider"] or "") == "anthropic" else "agent"))
                model_self_reported = bool(row["model_self_reported"]) if "model_self_reported" in row_keys and row["model_self_reported"] is not None else False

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
                    engine=engine,
                    llm_provider=llm_provider,
                    llm_model=row["llm_model"] or "",
                    model_self_reported=model_self_reported,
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
                           f.engine, f.llm_provider, f.llm_model, f.model_self_reported, f.total_generations,
                           COUNT(c.id) as candidate_count,
                           MAX(c.score) as best_score,
                           COALESCE(MAX(c.generation), 0) as current_generation,
                           v.baseline_json, v.treatment_json, v.comparison_json
                    FROM forges f
                    LEFT JOIN forge_candidates c ON f.id = c.forge_id
                    LEFT JOIN forge_validation v ON f.id = v.forge_id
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
                    item.update(_validation_summary(
                        item.pop("baseline_json", None),
                        item.pop("treatment_json", None),
                        item.pop("comparison_json", None),
                    ))
                    results.append(item)
                return results
            finally:
                conn.close()

    def delete_forge(self, forge_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM agent_tasks WHERE forge_id = ?", (forge_id,))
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
        baselines: Optional[Dict[str, Any]] = None,
    ) -> None:
        """``baseline`` is the primary (strongest fair) arm; ``baselines`` holds every arm run, keyed by arm name."""
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO forge_validation (forge_id, baseline_json, treatment_json, comparison_json, baselines_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(forge_id) DO UPDATE SET
                        baseline_json = excluded.baseline_json,
                        treatment_json = excluded.treatment_json,
                        comparison_json = excluded.comparison_json,
                        baselines_json = excluded.baselines_json
                    """,
                    (
                        forge_id,
                        json.dumps(baseline),
                        json.dumps(treatment),
                        json.dumps(comparison),
                        json.dumps(baselines) if baselines else None,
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
                    # None for rows saved before baseline arms existed (their `baseline` is the untargeted default).
                    "baselines": (json.loads(row["baselines_json"])
                                  if "baselines_json" in row.keys() and row["baselines_json"] else None),
                    "created_at": row["created_at"],
                }
            finally:
                conn.close()

    def create_agent_task(self, task: AgentTask) -> AgentTask:
        now = utc_now()
        if not task.created_at:
            task.created_at = now
        img_json = json.dumps(task.image_paths) if task.image_paths else None
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO agent_tasks (
                        id, forge_id, kind, status, system_prompt, user_prompt,
                        json_schema, image_paths_json, result_json, error, attempts,
                        created_at, claimed_at, completed_at, claimed_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task.id, task.forge_id, task.kind, task.status, task.system_prompt,
                        task.user_prompt, task.json_schema, img_json, task.result,
                        task.error, task.attempts, task.created_at, task.claimed_at,
                        task.completed_at, task.claimed_by,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return task

    def get_agent_task(self, task_id: str) -> Optional[AgentTask]:
        with self._lock:
            conn = self._connect()
            try:
                self._reclaim_expired_claims(conn)
                row = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
                if not row:
                    return None
                return self._row_to_agent_task(row)
            finally:
                conn.close()

    def list_agent_tasks(self, forge_id: Optional[str] = None, status: Optional[str] = None) -> List[AgentTask]:
        with self._lock:
            conn = self._connect()
            try:
                self._reclaim_expired_claims(conn)
                query = "SELECT * FROM agent_tasks WHERE 1=1"
                params: List[Any] = []
                if forge_id:
                    query += " AND forge_id = ?"
                    params.append(forge_id)
                if status:
                    query += " AND status = ?"
                    params.append(status)
                query += " ORDER BY created_at ASC"
                rows = conn.execute(query, tuple(params)).fetchall()
                return [self._row_to_agent_task(r) for r in rows]
            finally:
                conn.close()

    def _reclaim_expired_claims(self, conn: sqlite3.Connection) -> None:
        """A claim older than 10 min without a submit goes back to pending."""
        now_ts = datetime.now(timezone.utc).timestamp()
        rows = conn.execute("SELECT id, claimed_at FROM agent_tasks WHERE status = 'claimed'").fetchall()
        for r in rows:
            if r["claimed_at"]:
                try:
                    c_dt = datetime.fromisoformat(r["claimed_at"].replace("Z", "+00:00"))
                    if now_ts - c_dt.timestamp() > 600:
                        conn.execute(
                            "UPDATE agent_tasks SET status = 'pending', claimed_at = NULL, claimed_by = NULL WHERE id = ?",
                            (r["id"],),
                        )
                except Exception:
                    pass
        conn.commit()

    def claim_agent_task(self, task_id: str, claimed_by: str) -> Optional[AgentTask]:
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                self._reclaim_expired_claims(conn)
                row = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
                if not row or row["status"] not in ("pending", "claimed"):
                    return None
                # A claimed task can only be re-claimed by the same client (no mid-work theft).
                if row["status"] == "claimed" and row["claimed_by"] and row["claimed_by"] != claimed_by:
                    return None
                conn.execute(
                    "UPDATE agent_tasks SET status = 'claimed', claimed_at = ?, claimed_by = ? WHERE id = ?",
                    (now, claimed_by, task_id),
                )
                conn.commit()
                updated = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
                return self._row_to_agent_task(updated) if updated else None
            finally:
                conn.close()

    def increment_agent_task_attempts(self, task_id: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE agent_tasks SET attempts = attempts + 1 WHERE id = ?",
                    (task_id,),
                )
                conn.commit()
                row = conn.execute("SELECT attempts FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
                return row["attempts"] if row else 1
            finally:
                conn.close()

    def complete_agent_task(self, task_id: str, result: str) -> Optional[AgentTask]:
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE agent_tasks SET status = 'completed', result_json = ?, completed_at = ? WHERE id = ?",
                    (result, now, task_id),
                )
                conn.commit()
                updated = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
                return self._row_to_agent_task(updated) if updated else None
            finally:
                conn.close()

    def fail_agent_task(self, task_id: str, error: str) -> Optional[AgentTask]:
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE agent_tasks SET status = 'expired', error = ?, completed_at = ? WHERE id = ?",
                    (error, now, task_id),
                )
                conn.commit()
                updated = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
                return self._row_to_agent_task(updated) if updated else None
            finally:
                conn.close()

    def cancel_agent_tasks_for_forge(self, forge_id: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE agent_tasks SET status = 'cancelled' WHERE forge_id = ? AND status IN ('pending', 'claimed')",
                    (forge_id,),
                )
                conn.commit()
            finally:
                conn.close()

    def record_agent_heartbeat(self, client_name: str, client_version: str) -> None:
        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO agent_heartbeats (client_name, client_version, last_seen)
                    VALUES (?, ?, ?)
                    ON CONFLICT(client_name) DO UPDATE SET
                        client_version = excluded.client_version,
                        last_seen = excluded.last_seen
                    """,
                    (client_name, client_version, now),
                )
                conn.commit()
            finally:
                conn.close()

    def get_agent_heartbeat(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM agent_heartbeats ORDER BY last_seen DESC LIMIT 1").fetchone()
                if not row:
                    return None
                # A pre-handshake "unknown" ping must not mask a named client seen within the last minute.
                if row["client_name"] == "unknown-mcp-client":
                    named = conn.execute(
                        "SELECT * FROM agent_heartbeats WHERE client_name != 'unknown-mcp-client' "
                        "ORDER BY last_seen DESC LIMIT 1"
                    ).fetchone()
                    if named:
                        try:
                            gap = (datetime.fromisoformat(row["last_seen"].replace("Z", "+00:00"))
                                   - datetime.fromisoformat(named["last_seen"].replace("Z", "+00:00"))).total_seconds()
                            if gap <= 60.0:
                                return dict(named)
                        except Exception:
                            pass
                return dict(row)
            finally:
                conn.close()

    def _row_to_agent_task(self, row: sqlite3.Row) -> AgentTask:
        img_paths = json.loads(row["image_paths_json"]) if row["image_paths_json"] else []
        return AgentTask(
            id=row["id"],
            forge_id=row["forge_id"],
            kind=row["kind"],
            status=row["status"],
            system_prompt=row["system_prompt"],
            user_prompt=row["user_prompt"],
            json_schema=row["json_schema"],
            image_paths=img_paths,
            result=row["result_json"],
            error=row["error"],
            attempts=row["attempts"] or 0,
            created_at=row["created_at"],
            claimed_at=row["claimed_at"],
            completed_at=row["completed_at"],
            claimed_by=row["claimed_by"],
        )


_forge_store: Optional[ForgeStore] = None


def get_forge_store(db_path: Optional[str] = None) -> ForgeStore:
    global _forge_store
    if _forge_store is None or (db_path and _forge_store.db_path != db_path):
        _forge_store = ForgeStore(db_path)
    return _forge_store
