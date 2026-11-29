"""Process-wide cache: which databases have already had their startup prep run.

Why this exists
---------------
Hermes registers one plugin context engine process-wide and asks it for a
per-agent runtime via ``clone_for_agent()`` on every lane it starts (Telegram
lanes, cron ticks, mesh turns, subagents). The pre-fix ``clone_for_agent()``
constructed a whole new ``LCMEngine``, which re-ran every helper's
``_init_db``: DDL, FTS structural counts, versioned migrations, and — the
expensive part — ``UPDATE messages SET ingested_at = timestamp WHERE
ingested_at IS NULL``, a full-table scan that costs ~2.5s on an 811k-row,
1.9 GB store even when it changes zero rows. Add the FTS structural counts
(~0.24s) and one lane costs ~2.7s and six file descriptors to create.

All of that work is idempotent schema preparation for a database that is
already prepared. It belongs to the FIRST open in a process, not to every
lane.

What is deliberately NOT shared
-------------------------------
The connections are not shared, and neither is any runtime state. Two
alternative designs were built and measured against a real 1.9 GB store
before being rejected:

1. Give every clone the parent's single ``sqlite3.Connection``. Fails: one
   connection cannot serve concurrent lanes because ``with conn:`` issues
   BEGIN/COMMIT on the shared handle. Measured with 12 concurrent lanes: one
   ``SystemError: <method '__exit__' of 'sqlite3.Connection' objects>
   returned NULL without setting an exception`` and repeated ``database is
   locked`` — failures the pre-fix code did not have.

2. Pool one connection set per thread. Fails on this host: the gateway runs
   lanes on freshly created threads (116 distinct lane threads observed in one
   seat's log), so a per-thread pool leaks one live connection set per lane —
   the same unbounded growth the defect already caused, merely deferred.

Per-lane connections are therefore kept exactly as they were. What changes is
that a clone no longer re-does the one-time preparation work.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Prepared databases, keyed by (resolved absolute path, file identity string).
# Identity, not just path, so a replaced/rebuilt database file is prepared
# again rather than trusted on the strength of its old name.
_PREPARED_LOCK = threading.RLock()
_PREPARED_DATABASES: dict[tuple[str, tuple[int, int]], bool] = {}


def _database_key(db_path: Any) -> tuple[str, tuple[int, int]]:
    """Return a cache key that changes when the database file is replaced."""
    try:
        resolved = str(Path(db_path).resolve())
    except OSError:  # pragma: no cover - defensive
        resolved = str(db_path)
    try:
        st = os.stat(resolved)
        identity = (int(st.st_dev), int(st.st_ino))
    except OSError:
        # A database that does not exist yet cannot have been prepared.
        identity = (0, 0)
    return (resolved, identity)


def is_prepared(db_path: Any) -> bool:
    """Return True when this process has already prepared ``db_path``."""
    key = _database_key(db_path)
    with _PREPARED_LOCK:
        return _PREPARED_DATABASES.get(key, False)


def mark_prepared(db_path: Any) -> None:
    """Record that ``db_path`` is fully prepared for this process."""
    key = _database_key(db_path)
    with _PREPARED_LOCK:
        # Bounded: one entry per distinct database file this process has opened
        # (a fleet seat opens exactly one). A seat cannot accumulate rows here
        # without also accumulating distinct database files.
        _PREPARED_DATABASES[key] = True


def forget(db_path: Any) -> None:
    """Drop the prepared marker for ``db_path`` (used when storage is rebound)."""
    key = _database_key(db_path)
    with _PREPARED_LOCK:
        _PREPARED_DATABASES.pop(key, None)


def ensure_prepared_once(db_path: Any, prepare: Callable[[], Any]) -> bool:
    """Run ``prepare`` at most once per database per process.

    Returns ``True`` when ``prepare`` ran. A concurrent caller that loses the
    race waits for the winner and then returns ``False`` without repeating the
    work. If ``prepare`` raises, the marker is not recorded, so the next caller
    retries — a failed preparation must never be cached as success.
    """
    key = _database_key(db_path)
    with _PREPARED_LOCK:
        if _PREPARED_DATABASES.get(key):
            return False
        prepare()
        # Recompute the key: preparation may have created the file, changing
        # its file identity from "(absent)" to a real device/inode pair.
        _PREPARED_DATABASES[_database_key(db_path)] = True
        return True


def reset_prepared_databases() -> None:
    """Clear the whole cache (tests and profile rebinds)."""
    with _PREPARED_LOCK:
        _PREPARED_DATABASES.clear()


def prepared_database_count() -> int:
    with _PREPARED_LOCK:
        return len(_PREPARED_DATABASES)
