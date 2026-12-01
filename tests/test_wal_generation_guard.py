"""Regression tests for the 2026-11-30 WAL-generation incident patch.

Covers the four patch behaviors:
 1. permission helpers never drop POSIX locks (no open/close of existing artifacts);
 2. the OFD lock guard survives a stray close and blocks foreign close-time unlink;
 3. generation-lost close never checkpoints retired frames into the shared file;
 4. a true last close still ends the generation normally (guard does not wedge).

These tests fork/spawn real subprocesses and exercise real files; they are the
smallest shapes that reproduced the incident in the patchwork experiments.
"""
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from hermes_lcm import sqlite_util, wal_guard
from hermes_lcm.store import MessageStore


def _wal_visible(db: Path) -> bool:
    return db.with_name(db.name + "-wal").exists()


def _foreign_open_close(db: Path):
    script = (
        "import sqlite3\n"
        f"c = sqlite3.connect({str(db)!r}, timeout=5.0)\n"
        "c.execute('SELECT count(*) FROM messages').fetchone()\n"
        "c.close()\n"
    )
    return subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=30)


def _mkstore(db: Path):
    store = MessageStore(db)
    store.append("s1", {"role": "user", "content": "hello", "timestamp": 1.0})
    return store


def _posix_lock_probe(path: Path, start: int, length: int) -> str:
    """Foreign-process POSIX exclusive-lock probe: ``conflict`` or ``acquired``."""
    script = r'''
import fcntl, os, struct, sys
path, start, length = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if sys.platform == "darwin" or "bsd" in sys.platform:
    flock = struct.pack("@qqihh", start, length, 0, fcntl.F_WRLCK, os.SEEK_SET)
else:
    flock = struct.pack("@hhqqi", fcntl.F_WRLCK, os.SEEK_SET, start, length, 0)
fd = os.open(path, os.O_RDWR)
try:
    try:
        fcntl.fcntl(fd, fcntl.F_SETLK, flock)
        print("acquired")
    except BlockingIOError:
        print("conflict")
    except OSError as exc:
        print(f"error:{exc.errno}")
finally:
    os.close(fd)
'''
    out = subprocess.run(
        [sys.executable, "-c", script, str(path), str(start), str(length)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_helpers_do_not_open_existing_artifacts(tmp_path, monkeypatch):
    """The tighten path must touch no descriptor on the artifact itself."""
    db = tmp_path / "lcm.db"
    store = _mkstore(db)
    opens = []
    real_open = os.open

    def spy_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        try:
            target = os.readlink(f"/dev/fd/{fd}") if sys.platform == "darwin" else os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            target = ""
        if "lcm.db" in str(target):
            opens.append(str(target))
        return fd

    monkeypatch.setattr(os, "open", spy_open)
    sqlite_util._prepare_private_sqlite_file(db)
    sqlite_util._restrict_existing_sqlite_artifacts(db)
    monkeypatch.undo()
    store.close()
    assert opens == [], f"helpers opened live artifacts: {opens}"


def test_helpers_tighten_loose_files_without_lock_loss(tmp_path):
    """Loose (0644) artifacts are still tightened — and a foreign close cannot
    unlink the sidecars afterwards, because no lock-bearing fd was opened."""
    db = tmp_path / "lcm.db"
    fd = os.open(db, os.O_RDWR | os.O_CREAT, 0o644)
    os.close(fd)
    store = _mkstore(db)
    for suffix in ("", "-wal", "-shm"):
        p = db.with_name(db.name + suffix)
        if p.exists():
            os.chmod(p, 0o644)
    sqlite_util._restrict_existing_sqlite_artifacts(db)
    for suffix in ("", "-wal", "-shm"):
        p = db.with_name(db.name + suffix)
        assert (os.stat(p).st_mode & 0o777) == 0o600
    child = _foreign_open_close(db)
    assert child.returncode == 0
    assert _wal_visible(db), "foreign close unlinked the live WAL — lock loss regression"
    store.close()


def test_store_construction_then_foreign_close_keeps_sidecars(tmp_path):
    """The incident shape: live store + foreign open/read/close must not unlink."""
    db = tmp_path / "lcm.db"
    lane1 = _mkstore(db)
    lane2 = _mkstore(db)  # the per-clone construction path
    child = _foreign_open_close(db)
    assert child.returncode == 0
    assert _wal_visible(db), "WAL unlinked under live connections — incident regression"
    lane1.close()
    lane2.close()


def test_true_last_close_still_ends_generation(tmp_path):
    """The guard must not wedge the WAL: after every store closes cleanly, the
    sidecars are checkpointed and removed by the real last close."""
    db = tmp_path / "lcm.db"
    store = _mkstore(db)
    store.close()
    # In-process last close must end the generation in this isolated tmp_path;
    # a still-visible WAL means the guard wedged normal shutdown.
    assert not _wal_visible(db)
    rows = sqlite3.connect(str(db)).execute("SELECT count(*) FROM messages").fetchone()[0]
    assert rows == 1


def test_generation_loss_close_skips_checkpoint(tmp_path):
    """After an external unlink, close() must NOT fold stranded frames."""
    db = tmp_path / "lcm.db"
    store = MessageStore(db)
    store._conn.execute("PRAGMA wal_autocheckpoint=0")
    for i in range(1, 51):
        store.append("s1", {"role": "user", "content": "a" * 500, "timestamp": float(i)})
    store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        target = db.with_name(db.name + suffix)
        if target.exists():
            os.unlink(target)
    for i in range(51, 101):
        store.append("s1", {"role": "user", "content": "b" * 500, "timestamp": float(i)})
    store.close()  # must detect the loss and skip the checkpoint
    fresh = sqlite3.connect(str(db), timeout=5.0)
    stranded = fresh.execute("SELECT count(*) FROM messages WHERE store_id >= 51").fetchone()[0]
    fresh.close()
    assert stranded == 0, "retired-generation frames were checkpointed into the live file"


def test_generation_scan_does_not_drop_posix_locks(tmp_path):
    """The own-fd scan itself must not reproduce the close-drops-locks primitive.

    A dup()/close based scan is tempting for fd stability, but POSIX drops the
    process's locks even when the closed descriptor is a duplicate.  This test
    uses an unguarded SQLite connection so OFD locks cannot mask the result.
    """
    db = tmp_path / "lcm.db"
    conn = sqlite3.connect(str(db), timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, content TEXT)")
    conn.execute("INSERT INTO messages VALUES (1, 'x')")
    conn.commit()
    shm = db.with_name(db.name + "-shm")

    assert _posix_lock_probe(db, wal_guard._SHARED_FIRST, wal_guard._SHARED_SIZE) == "conflict"
    assert _posix_lock_probe(shm, wal_guard._SHM_DMS_BYTE, 1) == "conflict"
    inspection = wal_guard.inspect_generation(db, lock=False)
    assert inspection.scan_complete, inspection.scan_errors
    assert _posix_lock_probe(db, wal_guard._SHARED_FIRST, wal_guard._SHARED_SIZE) == "conflict"
    assert _posix_lock_probe(shm, wal_guard._SHM_DMS_BYTE, 1) == "conflict"

    # Control: a real independent open/close still drops the POSIX locks.
    fd = os.open(db, os.O_RDWR)
    os.close(fd)
    fd = os.open(shm, os.O_RDWR)
    os.close(fd)
    assert _posix_lock_probe(db, wal_guard._SHARED_FIRST, wal_guard._SHARED_SIZE) == "acquired"
    assert _posix_lock_probe(shm, wal_guard._SHM_DMS_BYTE, 1) == "acquired"
    conn.close()


def test_lockguard_supported_on_this_runtime():
    if sys.platform in ("linux", "darwin") or sys.platform.startswith("linux"):
        assert wal_guard.supported(), "OFD locks must be available on the incident fleet runtime"
