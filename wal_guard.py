"""WAL-generation lock guard for lcm.db — ported from Hermes core state.db.

Origin: ``persistence/sqlite/_state/lockguard.py`` in hermes-agent, which
protects ``state.db`` with the same mechanism. This port is stdlib-only so the
plugin never imports host internals.

Why this exists (incident 2026-11-30)
-------------------------------------
SQLite protects a live WAL generation with two POSIX advisory locks: a SHARED
lock on the main file's lock range and a shared lock on the dead-man-switch
(DMS) byte of ``lcm.db-shm``. A sibling process may checkpoint and unlink
``-wal``/``-shm`` at its own close only after taking those ranges EXCLUSIVE —
the "last closer" test. POSIX record locks are process-scoped and are cancelled
when *any* descriptor for the same inode is closed in the process, including a
raw ``os.open``/``os.close`` pair that never touches SQLite
(sqlite.org/howtocorrupt.html §2.2). Once SQLite's locks are silently dropped,
any short-lived process that opens and closes the database — a CLI invocation,
a doctor run, a backup — can pass the last-closer test and unlink the live
sidecars underneath every open connection. The stranded connections keep
writing to the deleted inode while new connections mint a replacement WAL
generation: two divergent pager universes checkpointing into one main file.
That is the corruption mechanism of the 2026-11-30 fleet incident.

This module adds the same two ranges as *open file description* locks
(``F_OFD_SETLK``) on the descriptors SQLite itself holds. OFD locks belong to
the open file description, not the process: a stray ``close()`` of any other
descriptor cannot cancel them, they die with the connection's own descriptor
(nothing to leak-track), and they conflict with a foreign EXCLUSIVE exactly
like SQLite's own POSIX locks — so the sibling close-time unlink is refused
while a guarded handle is open. The guard is lifted before the handle's own
close so a true last close still ends the generation normally; lifting it first
re-takes SQLite's POSIX lock on the same ranges, so the file is never
unprotected while its connection is still open. No-op on Windows and on
runtimes without OFD locks.

Verified on macOS/APFS with the fleet runtime (Python 3.14.9, SQLite 3.53.1):
the guard survives the permission-helper open/fchmod/close sequence, does not
block checkpoints or foreign readers/writers, and does not wedge a true last
close (lcm-incident-study-20261130 patchwork experiments 3 and 5).
"""

from __future__ import annotations

import logging
import os
import sqlite3
import struct
import sys
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# SQLite's unix VFS lock geometry (os_unix.c), stable across SQLite versions:
# the SHARED range on the main file and the dead-man-switch byte of the -shm.
_PENDING_BYTE = 0x40000000
_SHARED_FIRST = _PENDING_BYTE + 2
_SHARED_SIZE = 510
_SHM_DMS_BYTE = 128

if os.name == "nt":
    fcntl = None  # type: ignore[assignment]
    _F_OFD_SETLK: Optional[int] = None
    _F_RDLCK = _F_UNLCK = _SEEK_SET = _F_SETLK = 0
else:
    try:
        import fcntl

        # CPython exports F_OFD_SETLK from 3.12; the kernel ABI values are
        # stable: 37 on every Linux arch, 90 on XNU (bsd/sys/fcntl.h).
        _F_OFD_SETLK = getattr(
            fcntl, "F_OFD_SETLK", {"linux": 37, "darwin": 90}.get(sys.platform.rstrip("0123456789")))
        _F_RDLCK, _F_UNLCK, _SEEK_SET = fcntl.F_RDLCK, fcntl.F_UNLCK, os.SEEK_SET
        _F_SETLK = fcntl.F_SETLK
        if not callable(getattr(fcntl, "fcntl", None)):
            raise ImportError("fcntl module has no fcntl() callable")
    except (ImportError, AttributeError):
        fcntl = None  # type: ignore[assignment]
        _F_OFD_SETLK = None
        _F_RDLCK = _F_UNLCK = _SEEK_SET = _F_SETLK = 0

# struct flock layout: glibc/musl put type+whence first, Darwin/BSD last.
_FLOCK_FORMAT = "@qqihh" if sys.platform == "darwin" or "bsd" in sys.platform else "@hhqqi"

Identity = tuple[int, int]
Held = dict[Identity, tuple[int, int]]  # inode -> (start, length) range this handle guards

# Handles per guarded inode in this process. Several stores on one database share the
# same descriptors' locks (hold() locks every matching descriptor), so the LAST handle
# unlocks; counting per INODE rather than per fd means a recycled fd number can never
# be mistaken for a surviving lock.
_LOCK = threading.Lock()
_HANDLES: dict[Identity, int] = {}


def supported() -> bool:
    return _F_OFD_SETLK is not None


def _flock(lock_type: int, start: int, length: int) -> bytes:
    if _FLOCK_FORMAT == "@qqihh":
        return struct.pack(_FLOCK_FORMAT, start, length, 0, lock_type, _SEEK_SET)
    return struct.pack(_FLOCK_FORMAT, lock_type, _SEEK_SET, start, length, 0)


def _ofd_lock(fd: int, lock_type: int, start: int, length: int, *, cmd: Optional[int] = None) -> bool:
    """Apply a non-blocking OFD lock (process-owned POSIX with ``cmd=_F_SETLK``);
    False when the range is held EXCLUSIVE elsewhere."""
    assert fcntl is not None and _F_OFD_SETLK is not None
    try:
        fcntl.fcntl(fd, _F_OFD_SETLK if cmd is None else cmd, _flock(lock_type, start, length))
    except BlockingIOError:
        return False
    return True


def _identity(path: str) -> Optional[Identity]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def own_descriptors() -> Optional[list[tuple[int, Identity]]]:
    """Every ``(fd, (st_dev, st_ino))`` this process holds; None when unreadable."""
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        try:
            names = os.listdir(fd_dir)
        except OSError:
            continue
        found: list[tuple[int, Identity]] = []
        for name in names:
            if not name.isdigit():
                continue
            fd = int(name)
            try:
                st = os.fstat(fd)
            except OSError:
                continue
            found.append((fd, (st.st_dev, st.st_ino)))
        return found
    return None


def _own_fds_for(identities: set[Identity]):
    """Yield ``(fd, identity)`` for every descriptor of this process on one of *identities*."""
    for fd, ident in own_descriptors() or ():
        if ident in identities:
            yield fd, ident


def _guard_ranges(db_path) -> Held:
    base = os.fspath(db_path)
    ranges: Held = {}
    for path, rng in ((base, (_SHARED_FIRST, _SHARED_SIZE)), (base + "-shm", (_SHM_DMS_BYTE, 1))):
        ident = _identity(path)
        if ident is not None:
            ranges[ident] = rng
    return ranges


def hold(db_path, held: Optional[Held] = None) -> Held:
    """OFD-lock the guard ranges on every descriptor this process has open on the
    database and its ``-shm``. Returns the record :func:`release` needs; pass it back
    in to extend an existing handle (a ``-shm`` minted after the first hold).
    Idempotent per handle: re-locking an already-held inode is cheap and covers new
    descriptors without double-counting."""
    held = {} if held is None else held
    if not supported():
        return held
    ranges = _guard_ranges(db_path)
    try:
        with _LOCK:
            for fd, ident in _own_fds_for(set(ranges)):
                start, length = ranges[ident]
                if _ofd_lock(fd, _F_RDLCK, start, length) and ident not in held:
                    held[ident] = ranges[ident]
                    _HANDLES[ident] = _HANDLES.get(ident, 0) + 1
    except OSError:
        logger.debug("WAL lock guard unavailable for %s", os.fspath(db_path), exc_info=True)
    return held


def release(held: Held) -> None:
    """Drop this handle's claim; the last handle on an inode unlocks the range on every
    descriptor still referencing it. Call BEFORE the handle's own close so SQLite's
    close-time reset sees only real holders: a sibling process's intact locks still
    refuse the unlink, and a true last close ends the generation normally.

    The OFD copy is swapped back for the POSIX lock SQLite believes it still holds (a
    stray close may have cancelled the real one): unlocked outright, the still-open
    connection would let a sibling's close take EXCLUSIVE and unlink ``-wal``/``-shm``
    under it before its own close runs. SQLite's close upgrades or drops that
    process-owned lock itself, so a true last close is unaffected."""
    if not supported() or not held:
        return
    with _LOCK:
        to_unlock: Held = {}
        for ident, rng in held.items():
            remaining = _HANDLES.get(ident, 1) - 1
            if remaining > 0:
                _HANDLES[ident] = remaining
            else:
                _HANDLES.pop(ident, None)
                to_unlock[ident] = rng
        held.clear()
        if not to_unlock:
            return
        try:
            for fd, ident in _own_fds_for(set(to_unlock)):
                start, length = to_unlock[ident]
                _ofd_lock(fd, _F_RDLCK, start, length, cmd=_F_SETLK)  # never refused: our OFD lock excludes writers
                _ofd_lock(fd, _F_UNLCK, start, length)
        except OSError:
            pass


def sidecar_identity(db_path) -> dict[str, Optional[Identity]]:
    """Snapshot ``(st_dev, st_ino)`` for the WAL/SHM sidecars; None when absent.

    Pure stat — no descriptor is opened, so recording can never cancel a lock."""
    base = os.fspath(db_path)
    return {suffix: _identity(base + suffix) for suffix in ("-wal", "-shm")}


def generation_was_lost(recorded: dict[str, Optional[Identity]], db_path) -> bool:
    """True when a recorded sidecar generation no longer matches what the path names.

    Only entries recorded at open are compared: a sidecar that never existed at open
    (WAL not yet minted) cannot have been "lost". A vanished path or an identity
    mismatch both mean the generation this connection writes through is retired —
    its frames would checkpoint under page numbers the live generation has reassigned."""
    if not recorded:
        return False
    base = os.fspath(db_path)
    for suffix, ident in recorded.items():
        if ident is None:
            continue
        if _identity(base + suffix) != ident:
            return True
    return False


def disable_checkpoint_on_close(conn) -> bool:
    """Best-effort SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE (Python 3.12+ ``setconfig``).

    sqlite3's close() otherwise runs the internal last-connection checkpoint, which
    on a generation-lost handle folds retired WAL frames into the shared main file
    under wrong page numbers — the corruption write of the 2026-11-30 incident.
    Returns False on runtimes without the flag; callers then decide how to close."""
    flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
    setconfig = getattr(conn, "setconfig", None)
    if flag is None or setconfig is None:
        return False
    try:
        setconfig(flag, True)
    except Exception:
        logger.debug("could not set SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", exc_info=True)
        return False
    return True


def arm(db_path, held: Held, recorded: dict) -> None:
    """Record the first-seen sidecar identities into ``recorded`` and extend the
    caller's OFD lock guard in ``held``. Both dicts are caller-owned, one pair per
    store connection.

    Identities are fill-in-once: a suffix recorded as absent (WAL not yet minted at
    open) adopts the first identity it is later seen with, but a recorded identity
    is NEVER overwritten — overwriting after a generation replacement would make
    the replacement look legitimate and blind the close-time loss check. Re-arming
    is still useful after a late-minted ``-shm``: ``hold`` re-locks cheaply and
    covers descriptors that did not exist at the first hold."""
    current = sidecar_identity(db_path)
    for suffix, ident in current.items():
        if ident is not None and recorded.get(suffix) is None:
            recorded[suffix] = ident
    hold(db_path, held)


def close_connection_guarded(conn, db_path, *, held, recorded, log, owner: str) -> None:
    """Close discipline shared by the lcm stores (incident 2026-11-30).

    Ordering contract, mirroring the host's state.db holder:

    1. When the sidecar generation recorded at open was lost (unlinked or
       replaced underneath this connection), ANY checkpoint is the corruption
       write: this connection's frames belong to a retired generation whose
       page numbering the live database no longer shares, and checkpointing
       folds them into the shared main file under wrong page numbers
       (reproduced in the incident patchwork: a stranded close checkpointed
       105/105 frames of divergent rows into the shared file). So the
       close-time ``wal_checkpoint(PASSIVE)`` is skipped AND SQLite's own
       close-time checkpoint is disabled where the runtime allows it. The
       stranded frames are not folded; they survive only in the deleted inode
       until the last descriptor closes — capture before process exit is an
       operator/runbook concern, and the ERROR log is the tripwire.
    2. A healthy generation gets the normal passive checkpoint, unchanged.
    3. The lock guard is released BEFORE the close so SQLite's close-time
       reset sees only real holders and a true last close still ends the
       generation normally.
    4. The connection is closed.

    ``held`` and ``recorded`` are mutated nowhere; the caller owns clearing
    its own references. Exceptions inside the checkpoint attempt are
    best-effort exactly like the pre-incident close: logged, never raised.
    """
    lost = generation_was_lost(recorded, db_path)
    if lost:
        log.error(
            "%s: WAL/SHM generation recorded at open is GONE for %s — the live "
            "sidecars were unlinked or replaced underneath this connection. "
            "Skipping the close-time checkpoint and disabling SQLite's own "
            "close-time checkpoint so retired frames cannot be written into "
            "the current generation. Frames committed only to the retired WAL "
            "are preserved only until the last descriptor closes: capture the "
            "deleted inode before restarting this process (incident runbook).",
            owner, os.fspath(db_path),
        )
        if not disable_checkpoint_on_close(conn):
            log.error(
                "%s: this runtime cannot disable SQLite's close-time checkpoint; "
                "the connection is still closed, but a last-in-process close may "
                "checkpoint retired frames. Python 3.12+ is required for full protection.",
                owner,
            )
    else:
        try:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except sqlite3.Error:
            pass  # best-effort only; never mask the real close()
    release(held)
    conn.close()
