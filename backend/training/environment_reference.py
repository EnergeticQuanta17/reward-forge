"""Read the shared, tracked environment reference without mutating legacy configs."""
import json
from functools import lru_cache
from pathlib import Path
from copy import deepcopy

CATALOG_PATH = Path(__file__).resolve().parents[2] / 'frontend/src/config/environment-reference.json'

@lru_cache(maxsize=1)
def _catalog():
    # A backend-only distribution can omit frontend documentation; core training remains usable.
    if not CATALOG_PATH.is_file():
        return {}
    data = json.loads(CATALOG_PATH.read_text())
    if data.get('schemaVersion') != 1:
        raise ValueError('Unsupported environment reference schema')
    return data['environments']


def get_environment_reference(environment_id):
    """Return an isolated default-layout reference, or None for unknown plugins."""
    return deepcopy(_catalog().get(environment_id))
