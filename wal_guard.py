"""WAL-generation lock guard and close discipline for lcm.db.

Origin: the OFD-lock half is adapted from Hermes core ``state.db`` lockguard.
The generation-identity half is deliberately stronger than the first incident
candidate: it does not trust the first pathname identity seen after a long
DDL/migration window.  Instead, every guarded connection is attached and
inspected before caller-controlled writes, and identity comes from the actual
descriptors SQLite has open for ``lcm.db-wal`` / ``lcm.db-shm``.

Why this exists (incident 2026-11-30)
-------------------------------------

SQLite protects a live WAL generation with POSIX advisory locks on the main
file and on the dead-man-switch byte of ``-shm``.  POSIX record locks are
process scoped and are cancelled when *any* descriptor for the same inode is
closed in the process, including a raw ``os.open``/``os.close`` pair that never
touches SQLite.  Once those locks are lost, a foreign last close can unlink
``-wal``/``-shm`` underneath live connections.  Those connections keep writing
to the retired inode while new connections mint a replacement generation.  A
checkpoint through a retired connection then folds frames into the shared main
file using a page numbering the live database no longer shares — the corruption
write reproduced in the incident study.

This module layers two defenses:

* OFD (open-file-description) read locks duplicate SQLite's protective lock
  ranges.  Unlike POSIX locks they survive unrelated closes in this process,
  but still die automatically with the connection's own open file description.
* Generation-aware close inspects the process's own descriptors without
  opening or closing additional descriptors for the watched files.  If a
  descriptor naming this database's sidecar is unlinked or no longer matches
  the inode currently at that pathname, close is treated as retired-generation
  close: no passive checkpoint, and SQLite's own close-time checkpoint is
  disabled before close.

Patch-v2.1 close discipline: SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE is applied at
connect time on capable runtimes (Python 3.12+), so close can never perform an
unvalidated automatic checkpoint after the guard locks are released.  The only
close-path write is the manual validation-gated passive checkpoint inside the
held-lock window, revalidated immediately afterwards.  Consequence: ``-wal``
and ``-shm`` normally persist at rest even after a fully clean shutdown.
Operators copying ``lcm.db`` MUST copy the sidecars with it as one quiescent
snapshot or use the SQLite backup API; copying the main file alone silently
discards committed rows still waiting in the WAL.  On older runtimes the
legacy validate-then-checkpoint behaviour remains and the close window is
only partially mitigated; ``status()["close_checkpoint_disabled"]`` reports
which posture a connection has.

Descriptor race design
----------------------

A fd number is not a stable reference: it may close and be reused between
``listdir`` and ``fcntl``.  The obvious ``dup()``/validate/``close()`` pin is
not safe here: POSIX close-drops-locks semantics apply even to a duplicated
descriptor, so closing that duplicate would cancel SQLite's live POSIX locks
(including a concurrent writer's transient WAL locks).  The scanner therefore
performs no open or close on watched artifacts at all.  It fstats and
path-identifies the original descriptor, applies the OFD fcntl there, and
immediately revalidates that the same numbered descriptor still names the same
inode/path before accepting the lock.  This cannot make fd reuse impossible —
Unix provides no race-free fd-number pinning primitive that can later be
released without a close — but it removes the deterministic lock-drop bug and
reduces the reuse hazard to a tiny post-validation race, which is documented
rather than hidden.  The remaining platform limitation is fork: OFD locks are
shared across duplicated fork descriptors, so guarded connections must not be
used after a bare ``fork``.  macOS Python's spawn multiprocessing is safe;
pre-fork guards detect PID mismatch and refuse release in a child.

Platform support
----------------

The strict writable path requires:

* POSIX fcntl with ``F_OFD_SETLK``;
* a readable own-fd table (``/proc/self/fd`` or ``/dev/fd``);
* per-descriptor path identification (Darwin ``F_GETPATH`` or Linux procfs
  readlink).

Those are available on the fleet runtime (macOS/APFS, CPython 3.14.9, SQLite
3.53.1).  Writable guarded connections fail construction loudly when the
introspection or lock preflight is unavailable rather than silently degrading.
Read-only connections are allowed to degrade because they cannot write or
checkpoint the database, but their state remains visible in
``wal_guard_status()``.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import sqlite3
import stat as statmod
import struct
import sys
import tempfile
import threading
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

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
    _F_GETPATH: Optional[int] = None
else:
    try:
        import fcntl

        # CPython exports F_OFD_SETLK from 3.12; kernel ABI values are stable:
        # 37 on Linux archs, 90 on XNU (bsd/sys/fcntl.h).
        _F_OFD_SETLK = getattr(
            fcntl, "F_OFD_SETLK", {"linux": 37, "darwin": 90}.get(sys.platform.rstrip("0123456789")))
        _F_RDLCK, _F_UNLCK, _SEEK_SET = fcntl.F_RDLCK, fcntl.F_UNLCK, os.SEEK_SET
        _F_SETLK = fcntl.F_SETLK
        _F_GETPATH = getattr(fcntl, "F_GETPATH", None) if sys.platform == "darwin" else None
        if not callable(getattr(fcntl, "fcntl", None)):
            raise ImportError("fcntl module has no fcntl() callable")
    except (ImportError, AttributeError):
        fcntl = None  # type: ignore[assignment]
        _F_OFD_SETLK = None
        _F_RDLCK = _F_UNLCK = _SEEK_SET = _F_SETLK = 0
        _F_GETPATH = None

# struct flock layout: glibc/musl put type+whence first, Darwin/BSD last.
_FLOCK_FORMAT = "@qqihh" if sys.platform == "darwin" or "bsd" in sys.platform else "@hhqqi"

Identity = tuple[int, int]
Held = dict[Identity, tuple[int, int, frozenset]]  # inode -> (start, length, armed fd set) this handle guards

_LOCK = threading.Lock()


_LOCK_DEPTH = threading.local()  # per-thread critical-section nesting depth


@contextlib.contextmanager
def _critical():
    """One _LOCK critical section, tracked per-thread by depth.

    The depth lets the arm path enforce that acquisition+registration never
    run outside a critical section (the B-shaped mutation).  No serial is
    needed: same-section-ness is enforced by folding acquisition and
    registration into one function — not by comparing stamps across a seam
    that no longer exists (LCM-ATOMICITY-REVIEW-20261204).
    """
    with _LOCK:
        _LOCK_DEPTH.n = getattr(_LOCK_DEPTH, "n", 0) + 1
        try:
            yield
        finally:
            _LOCK_DEPTH.n -= 1
_HANDLES: dict[Identity, dict[int, int]] = {}  # inode -> {fd: refcount} across all guards
_HANDLES_PID: int | None = None
_ANNOUNCED_ARMED: set[str] = set()
_PREFLIGHT_LOCK = threading.Lock()
_PREFLIGHT: dict[str, object] | None = None


class WalGuardError(RuntimeError):
    """Base class for fail-loud WAL guard failures."""


class WalGuardUnavailableError(WalGuardError):
    """The required OFD/fd-introspection mechanism is unavailable or incomplete."""


class WalGenerationLostError(WalGuardError):
    """The connection is attached to a retired/replaced WAL generation."""


@dataclass(frozen=True)
class DescriptorObservation:
    """A validated snapshot of one process descriptor for a watched file.

    ``fd`` is the original fd number.  Validation and any fcntl are performed
    without opening or closing another descriptor for the watched file; callers
    still revalidate immediately after locking because fd-number reuse cannot be
    eliminated entirely on POSIX.
    """

    fd: int
    identity: Identity
    nlink: int
    size: int
    target: str
    suffix: str


@dataclass
class GenerationInspection:
    """Path + own-descriptor generation snapshot for one database."""

    current: dict[str, Optional[Identity]]
    observed: dict[str, list[DescriptorObservation]] = field(default_factory=dict)
    coherent: dict[str, list[DescriptorObservation]] = field(default_factory=dict)
    retired: dict[str, list[DescriptorObservation]] = field(default_factory=dict)
    scan_complete: bool = True
    scan_errors: list[str] = field(default_factory=list)
    locked: Held = field(default_factory=dict)
    lock_errors: list[str] = field(default_factory=list)

    @property
    def replacement_or_unlink_observed(self) -> bool:
        return any(self.retired.get(suffix) for suffix in ("-wal", "-shm"))


@dataclass(frozen=True)
class ArmResult:
    ok: bool
    attached: bool
    generation_lost: bool
    main_locked: bool
    shm_locked: bool
    errors: tuple[str, ...] = ()


def supported() -> bool:
    """Whether the constants needed for OFD locking exist.

    This is only a cheap capability gate.  Writable arming uses the active
    :func:`preflight` result, not this symbol-only answer.
    """
    return _F_OFD_SETLK is not None


def _flock(lock_type: int, start: int, length: int) -> bytes:
    if _FLOCK_FORMAT == "@qqihh":
        return struct.pack(_FLOCK_FORMAT, start, length, 0, lock_type, _SEEK_SET)
    return struct.pack(_FLOCK_FORMAT, lock_type, _SEEK_SET, start, length, 0)


def _ofd_lock(fd: int, lock_type: int, start: int, length: int, *, cmd: Optional[int] = None) -> bool:
    """Apply a non-blocking OFD lock (process-owned POSIX with ``cmd=_F_SETLK``).

    Returns False for a transient lock conflict.  Other fcntl errors propagate;
    callers decide whether that is a scan/release failure.
    """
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


def sidecar_identity(db_path) -> dict[str, Optional[Identity]]:
    """Snapshot ``(st_dev, st_ino)`` for existing WAL/SHM pathnames.

    This is a pure stat helper retained for diagnostics/tests.  It is not the
    authority for generation safety because it cannot tell which generation a
    connection is attached to; descriptor inspection below is the authority.
    """
    base = os.fspath(db_path)
    return {suffix: _identity(base + suffix) for suffix in ("-wal", "-shm")}


def _sqlite_file_path(database) -> Optional[str]:
    """Extract a local SQLite filename from a path or RFC-ish SQLite URI."""
    if isinstance(database, os.PathLike):
        return os.fspath(database)
    if not isinstance(database, str) or database == ":memory:":
        return None
    if database.startswith("file::memory:"):
        return None
    if not database.startswith("file:"):
        return database
    try:
        parsed = urllib.parse.urlsplit(database)
    except ValueError:
        return None
    if parsed.scheme != "file":
        return None
    if parsed.netloc not in ("", "localhost"):
        return None
    path = urllib.parse.unquote(parsed.path or "")
    return path or None


def _normal_match_path(path: str) -> str:
    # Linux procfs marks unlinked targets textually.  Darwin F_GETPATH keeps the
    # last pathname without a suffix.  Normalize both to the same comparison.
    if path.endswith(" (deleted)"):
        path = path[: -len(" (deleted)")]
    path = os.path.normpath(path)
    if sys.platform == "darwin":
        # The fleet volume is case-insensitive APFS.  os.path.normcase is a
        # no-op on Darwin, so fold explicitly.
        path = path.casefold()
    return path


def _watched_paths(db_path) -> dict[str, dict[str, str]]:
    """Canonical-match-path -> suffix -> literal path aliases for one database.

    SQLite may be opened through a symlinked parent or a symlinked database
    file, while kernel fd paths are resolved.  Watch both the literal absolute
    spelling and realpath variants.  This does not alter the path SQLite uses;
    it only recognizes descriptors belonging to it.
    """
    base = os.path.abspath(os.fspath(db_path))
    bases = {base}
    real_base = os.path.realpath(base)
    bases.add(real_base)
    bases.add(os.path.join(os.path.realpath(os.path.dirname(base)), os.path.basename(base)))
    watched: dict[str, dict[str, str]] = {}
    for one_base in bases:
        for suffix in ("", "-wal", "-shm"):
            literal = one_base + suffix
            watched.setdefault(_normal_match_path(literal), {})[suffix] = literal
    # If several aliases canonicalize to the same path they must agree on a
    # suffix; flatten to canonical -> suffix.  A collision would only arise for
    # pathological names containing "-wal" as a separate database and cannot be
    # disambiguated by pathname in any design.
    flattened: dict[str, dict[str, str]] = {}
    for canonical, suffix_map in watched.items():
        if len(suffix_map) == 1:
            flattened[canonical] = suffix_map
        else:
            # Different aliases of the same logical file normally produce the
            # same suffix for the same canonical path.  If not, prefer exact
            # matches in insertion order rather than dropping coverage.
            flattened[canonical] = suffix_map
    return flattened


def _fd_target_path(fd: int) -> str:
    """Path of an existing descriptor, raising OSError when unavailable."""
    if sys.platform == "darwin":
        if fcntl is None or _F_GETPATH is None:
            raise OSError("Darwin F_GETPATH is unavailable")
        raw = fcntl.fcntl(fd, _F_GETPATH, b"\x00" * 1024)
        return bytes(raw).split(b"\x00", 1)[0].decode("utf-8", "replace")
    if sys.platform.startswith("linux"):
        # procfs readlink is lock-neutral: it names the descriptor target without
        # opening or closing the artifact itself.
        target = os.readlink(f"/proc/self/fd/{fd}")
        if target.endswith(" (deleted)"):
            target = target[: -len(" (deleted)")]
        return target
    raise OSError(f"own-fd path introspection is unsupported on {sys.platform}")


def _fd_numbers() -> list[int]:
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        try:
            names = os.listdir(fd_dir)
        except OSError:
            continue
        return [int(name) for name in names if name.isdigit()]
    raise WalGuardUnavailableError("neither /proc/self/fd nor /dev/fd is readable")


def _descriptor_still_matches(fd: int, obs: DescriptorObservation) -> bool:
    """Whether one numbered fd still denotes the observed inode/path.

    This deliberately uses only ``fstat``/path introspection.  It must never
    open or close the watched artifact: closing even a duplicated descriptor
    would drop the process's POSIX locks on the inode.
    """
    try:
        st = os.fstat(fd)
        target = _fd_target_path(fd)
    except OSError:
        return False
    return (
        (st.st_dev, st.st_ino) == obs.identity
        and st.st_nlink == obs.nlink
        and _normal_match_path(target) == _normal_match_path(obs.target)
    )


def _scan_database_descriptors(
    db_path,
    *,
    on_match: Callable[[int, DescriptorObservation], None] | None = None,
) -> tuple[dict[str, list[DescriptorObservation]], bool, list[str]]:
    """Scan own fds without opening/closing watched artifacts.

    ``fstat`` and path lookup are safe lock-neutral operations.  The callback
    receives the original fd number and is responsible for post-fcntl
    revalidation; Unix has no close-safe way to pin another thread's fd number,
    so a tiny reuse race remains and is mitigated rather than denied.
    """
    watched = _watched_paths(db_path)
    observations: dict[str, list[DescriptorObservation]] = {"": [], "-wal": [], "-shm": []}
    errors: list[str] = []
    complete = True
    try:
        numbers = _fd_numbers()
    except WalGuardUnavailableError as exc:
        return observations, False, [str(exc)]

    for fd_number in numbers:
        try:
            st = os.fstat(fd_number)
        except OSError:
            # Closed before inspection. A closed descriptor can neither hold a
            # generation open nor checkpoint it, so this is not a scan failure.
            continue
        if not statmod.S_ISREG(st.st_mode):
            continue
        try:
            target = _fd_target_path(fd_number)
        except OSError as exc:
            # EBADF here means the descriptor vanished between fstat and path
            # introspection.  A closed descriptor can neither checkpoint nor
            # protect a generation, so treating that ordinary race as scan
            # corruption only creates false generation-loss positives in clone
            # storms.  Other introspection failures remain fail-closed: a live
            # regular file with no recoverable path might be the watched sidecar.
            if exc.errno == errno.EBADF:
                continue
            complete = False
            errors.append(f"fd {fd_number}: path introspection failed: {exc}")
            continue
        hit = watched.get(_normal_match_path(target))
        if not hit:
            continue
        # The same canonical path should only ever identify one suffix.
        # If a pathological alias collision produced several, choose the
        # exact suffix present in the target tail; otherwise use the first.
        if len(hit) == 1:
            suffix = next(iter(hit))
        elif target.endswith("-wal"):
            suffix = "-wal"
        elif target.endswith("-shm"):
            suffix = "-shm"
        else:
            suffix = ""
        obs = DescriptorObservation(
            fd=fd_number,
            identity=(st.st_dev, st.st_ino),
            nlink=st.st_nlink,
            size=st.st_size,
            target=target,
            suffix=suffix,
        )
        # Revalidate once before the callback. This shrinks the close/reuse
        # window but deliberately does not claim to eliminate it.
        if not _descriptor_still_matches(fd_number, obs):
            continue
        observations[suffix].append(obs)
        if on_match is not None:
            try:
                on_match(fd_number, obs)
            except Exception as exc:  # lock callbacks report their own details too
                complete = False
                errors.append(f"fd {fd_number} {suffix}: match callback failed: {exc}")
    return observations, complete, errors


def inspect_generation(db_path) -> GenerationInspection:
    """Inspect current sidecar paths and this process's descriptors.

    Purely read-only since v2.3a: scanning never locks.  OFD acquisition
    happens only in :func:`_lock_observations_for_arm`, under the process
    lock, so that acquisition and accounting registration are one atomic
    unit — a scan that locks cannot be atomic with its own registration,
    and that window is a live race (LCM-RA-RULING-20261204).
    """
    base = os.path.abspath(os.fspath(db_path))
    current = {
        "": _identity(base),
        "-wal": _identity(base + "-wal"),
        "-shm": _identity(base + "-shm"),
    }
    observed, complete, scan_errors = _scan_database_descriptors(base)
    # Close the stat/scan time-of-check race: if the pathname generation changed
    # while descriptors were being inspected, neither the before nor after view
    # is trustworthy on its own.  Use the after view for classification and mark
    # the scan incomplete so writable arming/close fails closed.
    current_after = {
        "": _identity(base),
        "-wal": _identity(base + "-wal"),
        "-shm": _identity(base + "-shm"),
    }
    if current_after != current:
        complete = False
        scan_errors.append(
            "sidecar path identity changed during own-fd scan: "
            f"before={current} after={current_after}"
        )
        current = current_after
    inspection = GenerationInspection(
        current=current,
        observed=observed,
        scan_complete=complete,
        scan_errors=scan_errors,
    )
    for suffix in ("-wal", "-shm"):
        current_identity = current[suffix]
        coherent: list[DescriptorObservation] = []
        retired: list[DescriptorObservation] = []
        for obs in observed.get(suffix, ()):
            if current_identity is not None and obs.identity == current_identity:
                coherent.append(obs)
            else:
                retired.append(obs)
        inspection.coherent[suffix] = coherent
        inspection.retired[suffix] = retired
    return inspection


def _lock_observations_for_arm(inspection: GenerationInspection, held: Held) -> None:
    """OFD-lock the validated observations of a completed scan AND register the
    accounting — one function, one critical section it owns itself, no seam.

    The critical section is managed INTERNALLY: acquisition and registration
    cannot be separated without rewriting this function's structure, and no
    call site can misplace them into different sections — the edit surface for
    the arm-atomicity race is deleted rather than guarded.
    """
    if getattr(_LOCK_DEPTH, "n", 0) != 0:
        raise WalGuardError(
            "arm acquisition/registration must own its critical section; "
            "re-entrant entry means the caller composes sections and the race window exists"
        )
    with _critical():
        _lock_observations_for_arm_locked(inspection, held)


def _lock_observations_for_arm_locked(inspection: GenerationInspection, held: Held) -> None:
    """Inner body of :func:`_lock_observations_for_arm`, runs inside its section.

    MUST be called under ``_LOCK``: acquisition here and the accounting
    registration in ``_handle_add`` directly after form one atomic unit, so a
    concurrent release either snapshots before this section (the locks do not
    exist yet — nothing of this arm's can be dropped) or after it (the live
    refcount already shows them).  The fcntls are non-blocking; the only
    blocking syscall inside is the bounded post-fcntl revalidation — a few
    matched descriptors, versus the hundreds the scan examines outside the
    lock (Option 1 of the v2.3a ruling).

    The fold is the enforcement: a separate registration call can be misplaced
    into its own critical section, and no serial check can catch that — the
    caller passes the serial of the section it is already in, true by
    construction.  Deleting the seam beats asserting across it
    (LCM-ATOMICITY-REVIEW-20261204).
    """
    if getattr(_LOCK_DEPTH, "n", 0) == 0:
        raise WalGuardError(
            "arm acquisition/registration running without any critical section; "
            "atomicity broken by construction"
        )
    locked: dict[Identity, list] = {}
    for suffix, observations in inspection.observed.items():
        if suffix == "":
            start, length = _SHARED_FIRST, _SHARED_SIZE
        elif suffix == "-shm":
            start, length = _SHM_DMS_BYTE, 1
        else:
            continue  # locking the WAL file itself is not part of SQLite's DMS design
        for obs in observations:
            try:
                acquired = _ofd_lock(obs.fd, _F_RDLCK, start, length)
            except OSError as exc:
                inspection.lock_errors.append(f"fd {obs.fd} {obs.suffix}: OFD lock error: {exc}")
                continue
            if not acquired:
                inspection.lock_errors.append(f"fd {obs.fd} {obs.suffix}: OFD read lock conflict")
                continue
            if not _descriptor_still_matches(obs.fd, obs):
                # The numbered fd closed/reused during the scan-to-lock window.
                # Do not account the lock as protecting SQLite.  Best-effort
                # unlock is safe: if it fails, the stray OFD lock dies with that
                # unrelated open-file description rather than with lcm.db.
                try:
                    _ofd_lock(obs.fd, _F_UNLCK, start, length)
                except OSError as exc:
                    inspection.lock_errors.append(
                        f"fd {obs.fd} {obs.suffix}: descriptor changed during OFD lock; cleanup unlock failed: {exc}"
                    )
                else:
                    inspection.lock_errors.append(
                        f"fd {obs.fd} {obs.suffix}: descriptor changed during OFD lock; lock ignored"
                    )
                continue
            entry = locked.setdefault(obs.identity, [start, length, set()])
            entry[2].add(obs.fd)
    inspection.locked = {
        ident: (val[0], val[1], frozenset(val[2])) for ident, val in locked.items()
    }
    # Registration is part of the same flow of control as acquisition — no
    # separate call site exists for a future edit to relocate.
    _handle_add(held, inspection.locked)


def _handle_add(held: Held, newly_locked: Held) -> None:
    """Add successful inode locks to one guard handle and the process per-fd accounting.

    The process accounting is a per-fd refcount because arms are process-wide:
    every arm OFD-locks every matching descriptor it finds, so different guards
    routinely hold the same fd.  A descriptor's lock may only be dropped when no
    live guard's armed set contains it — the count tracks exactly that.

    """
    global _HANDLES_PID
    if not _HANDLES:
        _HANDLES_PID = os.getpid()
    for ident, rng in newly_locked.items():
        start, length, new_fds = rng
        if ident in held:
            start, length, existing = held[ident]
            added = set(new_fds) - set(existing)
            if not added:
                continue
            held[ident] = (start, length, frozenset(set(existing) | set(new_fds)))
        else:
            added = set(new_fds)
            held[ident] = (start, length, frozenset(new_fds))
        fdcounts = _HANDLES.setdefault(ident, {})
        for fd in added:
            fdcounts[fd] = fdcounts.get(fd, 0) + 1


def _path_identity_map(db_path) -> dict[str, Optional[Identity]]:
    base = os.path.abspath(os.fspath(db_path))
    return {"": _identity(base), "-wal": _identity(base + "-wal"), "-shm": _identity(base + "-shm")}


def _generation_loss_details(
    inspection: GenerationInspection,
    recorded: dict[str, Optional[Identity]] | None = None,
) -> list[str]:
    details: list[str] = []
    if not inspection.scan_complete:
        details.append("own-fd scan incomplete: " + "; ".join(inspection.scan_errors[:4]))
    for suffix in ("-wal", "-shm"):
        retired = inspection.retired.get(suffix, ())
        if retired:
            current = inspection.current.get(suffix)
            sample = retired[0]
            details.append(
                f"{suffix} descriptor fd={sample.fd} inode={sample.identity} nlink={sample.nlink} "
                f"is retired; path currently names {current}"
            )
    if recorded:
        for suffix, ident in recorded.items():
            if ident is not None and inspection.current.get(suffix) != ident:
                details.append(
                    f"recorded {suffix} generation {ident} no longer matches path "
                    f"{inspection.current.get(suffix)}"
                )
    return details


def generation_was_lost(recorded: dict[str, Optional[Identity]], db_path) -> bool:
    """Conservative generation-loss verdict for compatibility callers."""
    inspection = inspect_generation(db_path)
    return bool(_generation_loss_details(inspection, recorded))


def disable_checkpoint_on_close(conn) -> bool:
    """Best-effort SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE (Python 3.12+)."""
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


def preflight(*, refresh: bool = False) -> dict[str, object]:
    """Actively verify OFD locking and own-fd path introspection.

    The probe uses a brand-new temporary file, so closing its descriptor cannot
    cancel any SQLite lock.  The result is cached per process; callers may pass
    ``refresh=True`` in tests.
    """
    global _PREFLIGHT
    with _PREFLIGHT_LOCK:
        if _PREFLIGHT is not None and not refresh and _PREFLIGHT.get("pid") == os.getpid():
            return dict(_PREFLIGHT)
        result: dict[str, object] = {"pid": os.getpid(), "ok": False, "detail": ""}
        if not supported():
            result["detail"] = "F_OFD_SETLK unavailable"
            _PREFLIGHT = result
            return dict(result)
        temp_path = None
        fd = None
        try:
            with tempfile.NamedTemporaryFile(prefix="lcm-wal-guard-preflight-", delete=False) as tmp:
                temp_path = tmp.name
            fd = os.open(temp_path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
            matches: list[DescriptorObservation] = []

            def capture(_pinned: int, obs: DescriptorObservation) -> None:
                matches.append(obs)

            observed, complete, errors = _scan_database_descriptors(temp_path, on_match=capture)
            main_matches = [obs for obs in observed.get("", ()) if obs.identity == (os.fstat(fd).st_dev, os.fstat(fd).st_ino)]
            if not complete:
                raise WalGuardUnavailableError("fd scan incomplete: " + "; ".join(errors[:3]))
            if not main_matches:
                raise WalGuardUnavailableError("own regular-file descriptor was not identified by path")
            pinned = os.dup(fd)
            try:
                if not _ofd_lock(pinned, _F_RDLCK, _SHARED_FIRST, _SHARED_SIZE):
                    raise WalGuardUnavailableError("OFD read lock was refused on a private probe file")
                _ofd_lock(pinned, _F_UNLCK, _SHARED_FIRST, _SHARED_SIZE)
            finally:
                os.close(pinned)
            result.update({"ok": True, "detail": "OFD lock and fd introspection probe passed"})
        except Exception as exc:
            result["detail"] = f"{type(exc).__name__}: {exc}"
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
        _PREFLIGHT = result
        return dict(result)


def introspection_supported() -> bool:
    if sys.platform == "darwin":
        return fcntl is not None and _F_GETPATH is not None
    if sys.platform.startswith("linux"):
        return os.path.isdir("/proc/self/fd")
    return False


def release(held: Held, db_path=None, *, log=None) -> list[str]:
    """Release one guard handle, preserving safety when POSIX re-lock fails.

    For each inode whose last handle is being released, the POSIX read lock is
    first restored on the same open file description.  Only after that succeeds is
    the OFD copy dropped.  If POSIX re-locking or scanning fails, the OFD lock
    is deliberately left in place and an error is returned/logged: the close
    window remains protected (or, if this is the owning connection's final
    close, the lock dies with that close).  Nothing silently fail-opens.
    """
    log = log or logger
    if not supported() or not held:
        return []
    errors: list[str] = []
    with _critical():
        if _HANDLES_PID is not None and _HANDLES_PID != os.getpid():
            return [
                f"guard handle accounting belongs to pid {_HANDLES_PID}, not forked pid {os.getpid()}; "
                "inherited OFD locks left untouched"
            ]
        # Per-fd exclusivity accounting.  Arms are process-wide — every arm
        # OFD-locks every matching descriptor in the process — so the same fd
        # routinely sits in several guards' armed sets.  An fd becomes
        # exclusively owned by this release only when its refcount reaches
        # zero, meaning no other live guard's armed set contains it.  Only
        # exclusively-owned fds may be OFD-unlocked; anything else belongs to
        # another guard — including descriptors armed fresh after this snapshot,
        # which can never be in this guard's set (the R-b interleaving).
        # Exclusivity is NOT snapshotted here.  It is decided by the live
        # refcount at the moment the unlock fcntl executes — see the second
        # locked section below.  A snapshot reads stale the instant it is
        # taken: a peer arming this caller's own still-open descriptors in
        # the scan window re-registers them, and any snapshot-time verdict
        # then unlocks protection the peer just acquired (Linda's v2.3a
        # race, reproduced red against df6f4dd before this fix).
        posix_ranges: dict[Identity, tuple[int, int]] = {}
        any_zeroed = False
        for ident, rng in list(held.items()):
            start, length, fds = rng
            fdcounts = _HANDLES.get(ident)
            for fd in fds:
                if fdcounts is not None and fd in fdcounts:
                    fdcounts[fd] -= 1
                    if fdcounts[fd] <= 0:
                        del fdcounts[fd]
                        any_zeroed = True
                else:
                    errors.append(
                        f"fd {fd} inode {ident}: untracked descriptor in release accounting; OFD lock left in place"
                    )
            if fdcounts is not None and not fdcounts:
                _HANDLES.pop(ident, None)
            posix_ranges[ident] = (start, length)
        held.clear()

    # Phase split per Linda's v2.3a ruling: blocking syscalls (the scan, the
    # fstat validations) run outside the lock; the non-blocking fcntls and the
    # exclusivity decision run inside it, where the decision reads LIVE
    # accounting at the moment it is acted on.
    if not any_zeroed:
        # Nothing became exclusively releasable — every descriptor this guard
        # held is still counted in other guards' sets.  No scan needed.
        if errors:
            for error in errors:
                log.error("WAL lock guard release degraded: %s", error)
        return errors

    validated: list[tuple[int, DescriptorObservation]] = []

    def validate_match(fd: int, obs: DescriptorObservation) -> None:
        if posix_ranges.get(obs.identity) is None:
            return
        if not _descriptor_still_matches(fd, obs):
            errors.append(
                f"fd {obs.fd} inode {obs.identity}: descriptor changed before release; OFD lock left in place"
            )
            return
        validated.append((fd, obs))

    def perform_locked_releases() -> None:
        with _critical():
            for fd, obs in validated:
                start, length = posix_ranges[obs.identity]
                if _HANDLES.get(obs.identity, {}).get(fd, 0) != 0:
                    # Another live guard's armed set contains this descriptor
                    # — including one armed fresh in the scan window, whose
                    # registration is exactly what the live read exists to see.
                    # The OFD lock is not this release's to drop.
                    continue
                try:
                    posix_ok = _ofd_lock(fd, _F_RDLCK, start, length, cmd=_F_SETLK)
                except OSError as exc:
                    errors.append(
                        f"fd {obs.fd} inode {obs.identity}: POSIX re-lock error before OFD release: {exc}; OFD lock left in place"
                    )
                    continue
                if not posix_ok:
                    errors.append(
                        f"fd {obs.fd} inode {obs.identity}: POSIX re-lock conflict before OFD release; OFD lock left in place"
                    )
                    continue
                try:
                    _ofd_lock(fd, _F_UNLCK, start, length)
                except OSError as exc:
                    errors.append(
                        f"fd {obs.fd} inode {obs.identity}: OFD unlock failed after POSIX re-lock: {exc}"
                    )

    if db_path is not None:
        _observed, complete, scan_errors = _scan_database_descriptors(
            db_path,
            on_match=validate_match,
        )
        perform_locked_releases()
        if not complete:
            errors.append("release scan incomplete; unmatched OFD locks left in place: " + "; ".join(scan_errors[:3]))
    else:
        # Legacy callers supplied no path.  Refusing to guess is safer than
        # scanning inode-only and locking an fd number after reuse.
        errors.append("release requires db_path for pinned descriptor validation; OFD locks left in place")
    if errors:
        for error in errors:
            log.error("WAL lock guard release degraded: %s", error)
    return errors


class WalConnectionGuard:
    """Per-connection generation identity, OFD handle, and close policy."""

    def __init__(
        self,
        db_path: str,
        *,
        owner: str,
        log,
        writable: bool,
        checkpoint_on_close: bool,
        strict: bool,
        preconnect_identity: dict[str, Optional[Identity]],
    ) -> None:
        self.db_path = os.path.abspath(os.fspath(db_path))
        self.owner = owner
        self.log = log or logger
        self.writable = writable
        self.checkpoint_on_close = checkpoint_on_close
        self.strict = strict
        self.preconnect_identity = dict(preconnect_identity)
        self.held: Held = {}
        self.recorded: dict[str, Optional[Identity]] = {"-wal": None, "-shm": None}
        self.attached = False
        self.generation_lost = False
        self.closed = False
        self.state = "new"
        self.errors: list[str] = []
        self.owner_pid = os.getpid()
        self.last_inspection: GenerationInspection | None = None
        # Whether SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE was successfully applied to the
        # guarded connection.  When true, close() can never perform an uncontrolled
        # automatic checkpoint after the guard locks are released; the only close-path
        # write is the manual validation-gated checkpoint inside the lock window.
        self.close_checkpoint_disabled = False

    def _degrade_or_raise(self, exc: WalGuardError) -> ArmResult:
        message = f"{self.owner}: {exc}"
        self.errors.append(message)
        if self.strict:
            self.state = "failed"
            raise exc
        self.state = "degraded"
        self.log.warning("%s — continuing only because this connection is read-only/degraded-tolerant", message)
        return ArmResult(False, self.attached, self.generation_lost, False, False, tuple(self.errors))

    def _arm_locked(self, conn, *, phase: str, require_attachment: bool) -> ArmResult:
        del conn  # the scan is process/descriptor based; conn is part of the API contract
        if os.getpid() != self.owner_pid:
            raise WalGuardUnavailableError(
                f"guard created in pid {self.owner_pid} cannot be re-armed or released in forked pid {os.getpid()}"
            )
        if not supported():
            return self._degrade_or_raise(WalGuardUnavailableError("F_OFD_SETLK unavailable"))
        if not introspection_supported():
            return self._degrade_or_raise(
                WalGuardUnavailableError(f"own-fd path introspection unsupported on {sys.platform}")
            )
        probe = preflight()
        if not probe.get("ok"):
            return self._degrade_or_raise(
                WalGuardUnavailableError(f"active WAL guard preflight failed: {probe.get('detail')}")
            )

        # P1 outside the lock: the scan and its fstat validations are the
        # network-bound syscalls — they must not serialize every guard in the
        # process while a network filesystem stalls (R-a, the open-path half).
        inspection = inspect_generation(self.db_path)
        # P2: non-blocking acquisition fcntls, bounded post-fcntl validation,
        # and accounting registration — one atomic unit inside the function's
        # own critical section, so no release can snapshot a state where these
        # locks exist but the accounting does not know them.
        _lock_observations_for_arm(inspection, self.held)
        self.last_inspection = inspection

        errors = list(inspection.scan_errors)
        if not inspection.scan_complete:
            return self._degrade_or_raise(
                WalGuardUnavailableError("own-fd scan incomplete during " + phase + ": " + "; ".join(errors[:4]))
            )
        if inspection.lock_errors:
            return self._degrade_or_raise(
                WalGuardUnavailableError("OFD arming incomplete during " + phase + ": " + "; ".join(inspection.lock_errors[:4]))
            )

        main_observations = inspection.observed.get("", ())
        if not main_observations:
            return self._degrade_or_raise(
                WalGuardUnavailableError(f"no own descriptor for {self.db_path} found during {phase}")
            )
        main_locked = any(obs.identity in self.held for obs in main_observations)
        if not main_locked:
            return self._degrade_or_raise(
                WalGuardUnavailableError(f"main-database OFD guard was not acquired during {phase}")
            )

        loss_details = _generation_loss_details(inspection)
        if loss_details:
            self.generation_lost = True
            self.state = "generation-lost"
            # Record the observed retired identities for diagnostics, never as
            # legitimate current generations.  The state remains loss.
            for suffix in ("-wal", "-shm"):
                observations = inspection.observed.get(suffix, ())
                if observations and self.recorded.get(suffix) is None:
                    self.recorded[suffix] = observations[0].identity
            return self._degrade_or_raise(
                WalGenerationLostError("retired WAL generation detected during " + phase + ": " + "; ".join(loss_details))
            )

        shm_locked = False
        sidecar_pairs = []
        wal_observations = inspection.observed.get("-wal", ())
        shm_observations = inspection.observed.get("-shm", ())
        if wal_observations or shm_observations:
            if not wal_observations or not shm_observations:
                return self._degrade_or_raise(
                    WalGuardUnavailableError(
                        f"partial WAL attachment during {phase}: wal_fds={len(wal_observations)} shm_fds={len(shm_observations)}"
                    )
                )
            for suffix, observations in (("-wal", wal_observations), ("-shm", shm_observations)):
                coherent = inspection.coherent.get(suffix, ())
                chosen = coherent[0] if coherent else observations[0]
                if self.recorded.get(suffix) is None:
                    self.recorded[suffix] = chosen.identity
                sidecar_pairs.append((suffix, chosen.identity))
            shm_locked = any(obs.identity in self.held for obs in shm_observations)
            if not shm_locked:
                return self._degrade_or_raise(
                    WalGuardUnavailableError(f"shm OFD guard was not acquired during {phase}")
                )
            self.attached = True
        elif require_attachment:
            return self._degrade_or_raise(
                WalGuardUnavailableError(
                    f"WAL attachment was not observable after {phase}; cannot prove generation identity"
                )
            )

        if self.state in ("new", "arming", "degraded"):
            self.state = "armed" if self.attached else "armed-unattached"
        key = self.db_path
        if self.attached and key not in _ANNOUNCED_ARMED:
            _ANNOUNCED_ARMED.add(key)
            self.log.info(
                "%s: WAL guard armed for %s (main inode %s, wal %s, shm %s)",
                self.owner,
                self.db_path,
                main_observations[0].identity,
                self.recorded.get("-wal"),
                self.recorded.get("-shm"),
            )
        else:
            self.log.debug(
                "%s: WAL guard arm phase=%s state=%s attached=%s db=%s",
                self.owner,
                phase,
                self.state,
                self.attached,
                self.db_path,
            )
        return ArmResult(True, self.attached, False, main_locked, shm_locked, tuple(self.errors))

    def arm(self, conn, *, phase: str = "connect", require_attachment: bool = False) -> ArmResult:
        """Arm or re-arm from current descriptor evidence.

        Identity is accepted only from a coherent descriptor observation.  A
        pathname inode is never adopted merely because it exists at arming time;
        that is the race that made the first patch accept a replacement as
        legitimate.
        """
        try:
            return self._arm_locked(conn, phase=phase, require_attachment=require_attachment)
        except WalGuardError:
            raise
        except Exception as exc:
            return self._degrade_or_raise(WalGuardUnavailableError(f"unexpected guard arming failure: {exc}"))

    def close(self, conn) -> None:
        """Generation-aware close for this connection.

        Healthy generations preserve the caller's historical checkpoint policy.
        Retired generations never receive a passive checkpoint and have SQLite's
        own close-time checkpoint disabled.  If the runtime cannot disable that
        close-time checkpoint, the connection is deliberately left open and a
        loud error is raised rather than performing the corruption write.
        """
        if self.closed:
            sqlite3.Connection.close(conn)
            return
        if os.getpid() != self.owner_pid:
            self.log.error(
                "%s: guarded connection created in pid %s is being closed in forked pid %s; "
                "closing without touching inherited OFD handle accounting",
                self.owner,
                self.owner_pid,
                os.getpid(),
            )
            sqlite3.Connection.close(conn)
            self.closed = True
            return

        inspection = inspect_generation(self.db_path)
        self.last_inspection = inspection
        loss_details = _generation_loss_details(inspection, self.recorded)
        lost = bool(loss_details)
        if lost:
            self.generation_lost = True
            self.state = "generation-lost"
            self.log.error(
                "%s: WAL/SHM generation loss detected for %s at close: %s. "
                "Skipping the close-time checkpoint and disabling SQLite's own "
                "close-time checkpoint so retired frames cannot be written into "
                "the current generation. Frames committed only to the retired WAL "
                "survive only while their deleted inode is open; capture them before restart.",
                self.owner,
                self.db_path,
                " | ".join(loss_details),
            )
            if not disable_checkpoint_on_close(conn):
                self.state = "pinned-generation-lost"
                message = (
                    f"{self.owner}: runtime cannot disable SQLite close-time checkpoint; "
                    "refusing to close a generation-lost connection because close could fold retired frames"
                )
                self.log.error(message)
                raise WalGuardUnavailableError(message)
        elif self.checkpoint_on_close:
            if not self.close_checkpoint_disabled:
                self.log.warning(
                    "%s: runtime cannot disable SQLite close-time checkpoint for %s; "
                    "the close window is only partially mitigated on this runtime",
                    self.owner,
                    self.db_path,
                )
            try:
                sqlite3.Connection.execute(conn, "PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.Error:
                pass  # best-effort, exactly like the pre-incident close path
            # The validation above is stale once the checkpoint completes.  The manual
            # checkpoint itself ran inside the held-lock window, but revalidate so a
            # replacement that slipped in is at least surfaced loudly before close.
            post = inspect_generation(self.db_path)
            post_loss = _generation_loss_details(post, self.recorded)
            if post_loss:
                self.generation_lost = True
                self.state = "generation-lost"
                self.log.error(
                    "%s: WAL/SHM generation loss detected for %s AFTER the close-time "
                    "checkpoint: %s. Frames may have been folded before the replacement "
                    "became visible; treat the store as suspect and validate from a copy.",
                    self.owner,
                    self.db_path,
                    " | ".join(post_loss),
                )

        release_errors = release(self.held, self.db_path, log=self.log)
        if release_errors:
            self.errors.extend(release_errors)
        sqlite3.Connection.close(conn)
        self.closed = True
        self.state = "closed-generation-lost" if lost else "closed"

    def status(self) -> dict[str, object]:
        inspection = self.last_inspection
        return {
            "owner": self.owner,
            "db_path": self.db_path,
            "state": self.state,
            "close_checkpoint_disabled": self.close_checkpoint_disabled,
            "strict": self.strict,
            "writable": self.writable,
            "attached": self.attached,
            "generation_lost": self.generation_lost,
            "checkpoint_on_close": self.checkpoint_on_close,
            "preconnect_identity": dict(self.preconnect_identity),
            "recorded": dict(self.recorded),
            "held": {ident: (r[0], r[1], sorted(r[2])) for ident, r in self.held.items()},
            "closed": self.closed,
            "errors": tuple(self.errors),
            "scan_complete": None if inspection is None else inspection.scan_complete,
            "observed_counts": None
            if inspection is None
            else {suffix: len(obs) for suffix, obs in inspection.observed.items()},
        }


class GuardedSQLiteConnection(sqlite3.Connection):
    """sqlite3.Connection subclass whose close is generation-aware."""

    def close(self) -> None:  # noqa: D102 - behavior documented on guard
        guard = getattr(self, "_lcm_wal_guard", None)
        if guard is None:
            super().close()
            return
        guard.close(self)

    def wal_guard_after_configure(self) -> None:
        guard = getattr(self, "_lcm_wal_guard", None)
        if guard is not None:
            # After journal_mode=WAL, a plain schema read attaches this handle
            # to the generation before any DDL/migration write.  Use the base
            # method so this probe cannot recursively enter the statement hook.
            sqlite3.Connection.execute(self, "SELECT name FROM sqlite_master LIMIT 0").fetchall()
            guard.arm(self, phase="configure", require_attachment=guard.writable)

    def wal_guard_finish_initialization(self) -> None:
        guard = getattr(self, "_lcm_wal_guard", None)
        if guard is not None:
            guard.arm(self, phase="initialization-complete", require_attachment=guard.writable)

    def wal_guard_status(self) -> dict[str, object]:
        guard = getattr(self, "_lcm_wal_guard", None)
        return {} if guard is None else guard.status()

    def _wal_guard_after_statement(self) -> None:
        guard = getattr(self, "_lcm_wal_guard", None)
        if guard is None or guard.closed or guard.attached:
            return
        # A brand-new/rollback-journal database must be allowed to convert to
        # WAL.  Arming here would pin the main-file shared range before
        # ``PRAGMA journal_mode=WAL`` and make that conversion lock itself out.
        # ``wal_guard_after_configure`` performs the first strict attachment
        # immediately after conversion instead.
        if guard.state == "pre-wal-conversion":
            return
        guard.arm(self, phase="statement-attach", require_attachment=False)

    def execute(self, *args, **kwargs):
        result = super().execute(*args, **kwargs)
        self._wal_guard_after_statement()
        return result

    def executemany(self, *args, **kwargs):
        result = super().executemany(*args, **kwargs)
        self._wal_guard_after_statement()
        return result

    def executescript(self, *args, **kwargs):
        result = super().executescript(*args, **kwargs)
        self._wal_guard_after_statement()
        return result

    def commit(self) -> None:
        super().commit()
        self._wal_guard_after_statement()


def connect(
    database,
    *args,
    owner: str = "sqlite",
    log=None,
    writable: bool = True,
    checkpoint_on_close: bool = False,
    strict: bool | None = None,
    **kwargs,
):
    """Guarded drop-in replacement for ``sqlite3.connect`` on lcm.db files.

    The function attaches to any already-WAL generation with a read of
    ``sqlite_master`` before the caller can issue writes.  That is the first
    phase of the arming protocol; descriptor inspection is the second.  A
    replacement before attachment is coherent (this connection attaches to the
    replacement); a replacement after attachment is visible as a retired exact-
    path descriptor and can never be adopted as this connection's identity.
    """
    db_file = _sqlite_file_path(database)
    if db_file is None or db_file == ":memory:":
        return sqlite3.connect(database, *args, **kwargs)
    if "factory" in kwargs:
        raise TypeError("wal_guard.connect does not accept a caller-supplied factory")
    if strict is None:
        strict = bool(writable)
    log = log or logger
    db_abs = os.path.abspath(db_file)
    preconnect = sidecar_identity(db_abs)

    def factory(*factory_args, **factory_kwargs):
        conn = GuardedSQLiteConnection(*factory_args, **factory_kwargs)
        conn._lcm_wal_guard = WalConnectionGuard(  # noqa: SLF001 - same module construction seam
            db_abs,
            owner=owner,
            log=log,
            writable=writable,
            checkpoint_on_close=checkpoint_on_close,
            strict=strict,
            preconnect_identity=preconnect,
        )
        return conn

    conn = sqlite3.connect(database, *args, factory=factory, **kwargs)
    conn._lcm_wal_guard.close_checkpoint_disabled = disable_checkpoint_on_close(conn)  # noqa: SLF001
    try:
        # Do not pin the main-file lock range while the database is still in a
        # rollback-journal mode: converting it to WAL legitimately needs the
        # exclusive lock, and our OFD read lock would conflict with that upgrade.
        # A non-WAL database has no WAL generation yet, so there is nothing to
        # misrecord; the post-conversion configure hook performs phase two before
        # DDL/migrations.  For an already-WAL database, a pure schema read attaches
        # to the existing generation before the caller can issue writes.
        mode_row = sqlite3.Connection.execute(conn, "PRAGMA journal_mode").fetchone()
        if mode_row and str(mode_row[0]).lower() == "wal":
            sqlite3.Connection.execute(conn, "SELECT name FROM sqlite_master LIMIT 0").fetchall()
            conn._lcm_wal_guard.arm(conn, phase="connect", require_attachment=False)  # noqa: SLF001
        else:
            conn._lcm_wal_guard.state = "pre-wal-conversion"  # noqa: SLF001
    except BaseException:
        # Even an arming failure must use the generation-aware close: a strict
        # failure can be the first detection that this handle is attached to a
        # retired WAL, and a raw close-time checkpoint is exactly the write the
        # guard exists to suppress.  Preserve the original arming exception if
        # the emergency close itself cannot complete.
        try:
            conn.close()
        except Exception:
            log.error("%s: guarded emergency close after arming failure raised", owner, exc_info=True)
        raise
    return conn


def validate_connection(conn, *, owner: str = "sqlite", require_attachment: bool = True) -> ArmResult:
    """Re-arm/validate a guarded connection after initialization writes."""
    guard = getattr(conn, "_lcm_wal_guard", None)
    if guard is None:
        raise WalGuardUnavailableError(f"{owner}: connection is not WAL-guarded")
    return guard.arm(conn, phase=f"{owner}-explicit-validation", require_attachment=require_attachment)


def close_connection_guarded(
    conn,
    db_path,
    *,
    held=None,
    recorded=None,
    log=None,
    owner: str,
    checkpoint_on_close: bool = True,
) -> None:
    """Close a guarded or legacy raw connection with generation-aware policy.

    Store classes keep calling this seam.  New connections are normally
    ``GuardedSQLiteConnection`` and their guard owns the close.  The raw fallback
    exists for tests/ad-hoc injected connections; it cannot provide OFD protection
    but still refuses the retired-generation checkpoint when descriptor evidence
    is visible.
    """
    log = log or logger
    guard = getattr(conn, "_lcm_wal_guard", None)
    if guard is not None:
        guard.close(conn)
        return

    # Raw fallback: conservative inspection, no lock ownership.  This is better
    # than the incident-era close but is not a substitute for wal_guard.connect.
    inspection = inspect_generation(db_path)
    loss_details = _generation_loss_details(inspection, recorded or {})
    if loss_details:
        log.error(
            "%s: WAL/SHM generation loss detected for %s on a raw connection: %s; disabling close-time checkpoint",
            owner,
            os.fspath(db_path),
            " | ".join(loss_details),
        )
        if not disable_checkpoint_on_close(conn):
            raise WalGuardUnavailableError(
                f"{owner}: cannot disable close-time checkpoint on raw generation-lost connection"
            )
    elif checkpoint_on_close:
        try:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except sqlite3.Error:
            pass
    if held:
        release(held, db_path, log=log)
    conn.close()


def finish_initialization(conn, *, owner: str) -> None:
    """Validate the two-phase arming protocol after DDL/migrations."""
    validate_connection(conn, owner=owner, require_attachment=True)


def _reset_process_state_for_tests() -> None:
    """Test-only reset of global counters; never use while connections are open."""
    global _PREFLIGHT, _HANDLES_PID
    with _critical():
        _HANDLES.clear()
        _HANDLES_PID = None
    with _PREFLIGHT_LOCK:
        _PREFLIGHT = None
    _ANNOUNCED_ARMED.clear()
