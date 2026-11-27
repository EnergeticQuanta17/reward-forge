#!/usr/bin/env bash
set -euo pipefail

# scripts/export_showcase.sh <forge_id> [slug]
# Exports a completed Forge run into frontend/public/showcase/<slug>/
# API_BASE=http://127.0.0.1:8000 (default) selects the backend that serves /api/forge/<id>/showcase (media included).

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <forge_id> [slug]"
  echo "Example: $0 forge_123 hopper-high-jump"
  exit 1
fi

FORGE_ID="$1"
SLUG="${2:-$FORGE_ID}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${PROJECT_ROOT}/frontend/public/showcase/${SLUG}"
TEMP_ZIP="$(mktemp /tmp/showcase_XXXXXX.zip)"

mkdir -p "${TARGET_DIR}"

echo "==> Exporting Forge ${FORGE_ID} to showcase slug: ${SLUG}"

# Check if backend API is reachable
API_BASE="${API_BASE:-http://127.0.0.1:8000}"
if curl -s -f -o "${TEMP_ZIP}" "${API_BASE}/api/forge/${FORGE_ID}/showcase"; then
  echo "==> Downloaded showcase bundle from backend API"
  unzip -q -o "${TEMP_ZIP}" -d "${TARGET_DIR}"
  rm -f "${TEMP_ZIP}"
else
  echo "==> Backend API not responding at ${API_BASE}. Exporting via Python directly..."
  PYTHONPATH="${PROJECT_ROOT}/backend" "${PROJECT_ROOT}/backend/venv/bin/python" - <<EOF
import os
import sys
import json
import zipfile
import io
from pathlib import Path

from database.forge_store import ForgeStore
from forge.report import build_report_data, generate_markdown_report

store = ForgeStore(db_path="${PROJECT_ROOT}/backend/database/forge.db")
forge = store.get_forge("${FORGE_ID}")
if not forge:
    print(f"Error: Forge '${FORGE_ID}' not found in database.", file=sys.stderr)
    sys.exit(1)

report_data = build_report_data(forge)
md_content = generate_markdown_report(report_data)

target = Path("${TARGET_DIR}")
target.mkdir(parents=True, exist_ok=True)

(target / "report.json").write_text(json.dumps(report_data, indent=2))
(target / "report.md").write_text(md_content)
print(f"Successfully exported report.json and report.md to {target}")
EOF
fi

# Static hosts serve files as "other"; zip extraction can leave them owner-only.
chmod -R a+rX "${TARGET_DIR}"
echo "==> Showcase export complete: ${TARGET_DIR}"
ls -la "${TARGET_DIR}"
