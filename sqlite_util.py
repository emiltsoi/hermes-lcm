"""SQLite lock-contention helpers shared by the LCM engine.

Isolated from ``engine.py`` (WS5 seam): lock-contention detection, bounded
``busy_timeout`` changes, and transaction-preserving savepoints are pure SQLite
concerns with no engine state. Callers keep their own policy constants (for
example the session-end timeout budget).
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import sqlite3
import stat
import uuid
from contextlib import contextmanager
from typing import Iterator, List


_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_PRIVATE_SQLITE_MODE = 0o600

# Closing ANY descriptor for a file releases every POSIX advisory lock this
# process holds on that inode — including the locks SQLite holds through
# already-open connections (the WAL dead-man-switch). Tightening an artifact
# through a regular open/fchmod/close descriptor therefore unlocks every live
# connection in the process, and a sibling process can then take SQLite's
# last-connection path at its own close, checkpoint, and unlink the live
# -wal/-shm while this process keeps writing to the deleted generation. See
# "POSIX advisory locks canceled by a separate thread doing close()" in
# https://sqlite.org/howtocorrupt.html and upstream issue
# stephenschoettler/hermes-lcm#588. Reproduced on macOS/APFS with the fleet
# runtime in the 2026-11-30 incident study: one helper pass plus one foreign
# close produced deleted sidecars, SQLITE_IOERR_SHORT_READ on fresh
# connections, and a replacement zero-byte WAL generation.
#
# The tighten path below therefore never opens an existing artifact: chmod is
# issued relative to the already-open directory descriptor with no-follow
# semantics, which touches no lock-bearing descriptor at all. Only brand-new
# files (O_CREAT|O_EXCL) are opened — a fresh inode cannot carry this
# process's locks, so closing that descriptor is always safe.
#
# Platform note: Linux upstream PR #597 uses O_PATH + /proc/self/fd for the
# same invariant. O_PATH does not exist on macOS, but os.chmod supports
# dir_fd + follow_symlinks=False there (verified on the fleet runtime), which
# is strictly lock-neutral on every platform.


def _sqlite_artifact_error(path: Path, reason: str) -> OSError:
    return OSError(errno.EPERM, f"refusing SQLite artifact {path.name!r}: {reason}", str(path))


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _validate_sqlite_artifact(path: Path, file_stat: os.stat_result) -> None:
    if not stat.S_ISREG(file_stat.st_mode):
        raise _sqlite_artifact_error(path, "not a regular file")
    if file_stat.st_nlink != 1:
        raise _sqlite_artifact_error(path, "link count is not one")


def _require_sqlite_artifact_absent(path: Path, *, directory_fd: int) -> None:
    """Accept a vanished sidecar only while its directory entry stays absent."""
    try:
        current = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    _validate_sqlite_artifact(path, current)
    raise _sqlite_artifact_error(path, "directory entry changed while opening")


def _open_private_sqlite_directory(path: Path) -> int:
    directory = path.parent
    expected = os.stat(directory, follow_symlinks=False)
    if not stat.S_ISDIR(expected.st_mode):
        raise _sqlite_artifact_error(path, "parent is not a regular directory")
    if expected.st_mode & 0o022:
        raise _sqlite_artifact_error(path, "parent directory is writable by another user")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    directory_fd = os.open(directory, flags)
    opened = os.fstat(directory_fd)
    if not stat.S_ISDIR(opened.st_mode) or not _same_file_identity(expected, opened):
        os.close(directory_fd)
        raise _sqlite_artifact_error(path, "parent directory changed while opening")
    return directory_fd


def _chmod_sqlite_artifact_at(
    path: Path,
    *,
    directory_fd: int,
    create: bool,
    allow_sidecar_disappearance: bool = False,
) -> bool:
    expected: os.stat_result | None
    try:
        expected = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        if not create:
            return False
        expected = None
    if expected is not None:
        _validate_sqlite_artifact(path, expected)
        if stat.S_IMODE(expected.st_mode) == _PRIVATE_SQLITE_MODE:
            # Already private: opening and closing it would release this
            # process's SQLite locks on the inode for no benefit. Steady state
            # (every artifact the plugin or SQLite itself created) exits here,
            # so a prepare/restrict pass over a live database opens nothing.
            return True

    if expected is None:
        # Creation: O_CREAT|O_EXCL means only a brand-new inode is ever opened.
        # No process can hold POSIX locks on an inode that did not exist a
        # moment ago, so closing this descriptor cannot cancel anything.
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        flags |= os.O_CREAT | os.O_EXCL
        try:
            fd = os.open(path.name, flags, _PRIVATE_SQLITE_MODE, dir_fd=directory_fd)
        except FileExistsError:
            return _chmod_sqlite_artifact_at(
                path,
                directory_fd=directory_fd,
                create=False,
            )
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                raise _sqlite_artifact_error(path, "not a regular file")
            # The mode argument to os.open is masked by the process umask.
            # Closing this exact fd is lock-safe because O_CREAT|O_EXCL proves
            # it is a brand-new inode: no SQLite connection could already hold
            # POSIX locks on it.  Therefore force the private mode while the
            # provably-new inode is still open rather than reopening by path.
            if not hasattr(os, "fchmod"):
                raise _sqlite_artifact_error(path, "fchmod is unavailable on this platform")
            os.fchmod(fd, _PRIVATE_SQLITE_MODE)
            tightened = os.fstat(fd)
            if stat.S_IMODE(tightened.st_mode) != _PRIVATE_SQLITE_MODE:
                raise _sqlite_artifact_error(path, "could not force private mode on new file")
        finally:
            os.close(fd)
        return True

    # Tighten an existing artifact WITHOUT opening it. os.chmod with
    # dir_fd + follow_symlinks=False involves no descriptor on the artifact,
    # so no POSIX lock this process holds on the inode can be cancelled.
    # A symlink swapped in after the validation above is chmodded as a link
    # (a no-op on the target) — never followed to an unrelated file; the
    # post-chmod identity re-check below fails closed on any other swap.
    try:
        os.chmod(path.name, _PRIVATE_SQLITE_MODE, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        if not allow_sidecar_disappearance:
            raise
        _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
        return False
    except NotImplementedError as exc:  # pragma: no cover - unsupported POSIX platform
        # Never fall back to path.chmod(): that follows a swapped symlink and
        # reopens the exact race this helper exists to prevent.  Unsupported
        # platforms fail closed instead of silently weakening the wrong file.
        raise _sqlite_artifact_error(
            path,
            "dir_fd/no-follow chmod is unsupported; refusing symlink-following fallback",
        ) from exc
    try:
        restricted = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        if not allow_sidecar_disappearance:
            raise
        _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
        return False
    if not _same_file_identity(expected, restricted):
        raise _sqlite_artifact_error(path, "directory entry changed while restricting permissions")
    if restricted.st_nlink == 0 and allow_sidecar_disappearance:
        _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
        return False
    if restricted.st_nlink != 1:
        raise _sqlite_artifact_error(path, "link count changed while restricting permissions")
    return True


def _restrict_existing_sqlite_artifacts(db_path: Path) -> None:
    """Restrict verified, single-link SQLite files without following links."""
    if os.name != "posix":  # pragma: no cover - unsupported platform
        raise _sqlite_artifact_error(
            db_path,
            "lock-neutral artifact restriction requires POSIX dir_fd/no-follow operations",
        )

    directory_fd = _open_private_sqlite_directory(db_path)
    try:
        _chmod_sqlite_artifact_at(
            db_path,
            directory_fd=directory_fd,
            create=False,
        )
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _chmod_sqlite_artifact_at(
                db_path.with_name(db_path.name + suffix),
                directory_fd=directory_fd,
                create=False,
                allow_sidecar_disappearance=True,
            )
    finally:
        os.close(directory_fd)


def _prepare_private_sqlite_file(path: Path) -> None:
    """Create or tighten one SQLite file and its existing sidecars safely."""
    if os.name != "posix":  # pragma: no cover - unsupported platform
        raise _sqlite_artifact_error(
            path,
            "lock-neutral SQLite file preparation requires POSIX dir_fd/no-follow operations",
        )

    directory_fd = _open_private_sqlite_directory(path)
    try:
        _chmod_sqlite_artifact_at(path, directory_fd=directory_fd, create=True)
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _chmod_sqlite_artifact_at(
                path.with_name(path.name + suffix),
                directory_fd=directory_fd,
                create=False,
                allow_sidecar_disappearance=True,
            )
    finally:
        os.close(directory_fd)


def _is_sqlite_locked_error(exc: BaseException) -> bool:
    """Return True when an exception chain represents SQLite lock contention."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if isinstance(current, sqlite3.Error) and "locked" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def _sqlite_busy_timeout_ms(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA busy_timeout").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


@contextmanager
def _sqlite_savepoint(conn: sqlite3.Connection) -> Iterator[None]:
    """Isolate helper writes without taking ownership of a caller transaction."""
    # UUID hex contains only identifier-safe characters and keeps every nested
    # helper's SAVEPOINT name unique with a fixed upper bound on name length.
    name = f"lcm_{uuid.uuid4().hex}"
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        try:
            conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
        finally:
            conn.execute(f"RELEASE SAVEPOINT {name}")
        raise
    else:
        conn.execute(f"RELEASE SAVEPOINT {name}")


@contextmanager
def _temporary_sqlite_busy_timeout(
    connections: List[sqlite3.Connection | None],
    timeout_ms: int,
) -> Iterator[None]:
    """Temporarily bound SQLite lock waits for gateway-critical paths."""
    bounded_timeout = max(0, int(timeout_ms))
    originals: list[tuple[sqlite3.Connection, int]] = []
    for conn in connections:
        if conn is None:
            continue
        original = _sqlite_busy_timeout_ms(conn)
        conn.execute(f"PRAGMA busy_timeout={bounded_timeout}")
        originals.append((conn, original))
    try:
        yield
    finally:
        for conn, original in reversed(originals):
            conn.execute(f"PRAGMA busy_timeout={original}")
