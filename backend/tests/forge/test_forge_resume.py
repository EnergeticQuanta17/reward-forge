import os
import tempfile
import pytest
from unittest.mock import patch, MagicMock

os.environ["FORGE_LLM_PROVIDER"] = "fake"

from database.forge_store import ForgeStore
from forge.models import ForgeRecord
from forge.orchestrator import ForgeOrchestrator


@pytest.mark.asyncio
async def test_forge_resume_on_startup():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "forge_resume_test.db")
        store = ForgeStore(db_path)

        # Create a forge record left in running status before restart
        record = ForgeRecord(
            id="fg_interrupted",
            goal="Survive and balance",
            environment_id="CartPole-v1",
            preset="quick",
            status="running",
        )
        store.create_forge(record)

        fake_queue = MagicMock()
        fake_lineage = MagicMock()
        orchestrator = ForgeOrchestrator(
            forge_store=store,
            queue_manager=fake_queue,
            lineage_store=fake_lineage,
        )

        with patch.object(orchestrator, "_run", return_value=None):
            await orchestrator.resume_all()
            assert "fg_interrupted" in orchestrator.tasks
            assert not orchestrator.pause_flags.get("fg_interrupted", True)
