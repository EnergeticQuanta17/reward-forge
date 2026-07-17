"""Database package for RL Studio.

Currently provides a lightweight SQLite-backed store for training session
summaries (used by the Past Experiments feature and the session reload UX).
"""
from database.session_store import SessionStore, get_session_store

__all__ = ["SessionStore", "get_session_store"]
