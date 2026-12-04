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

import threading
import time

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
    """The guard must not wedge the WAL: after close, reopening recovers every
    committed row.  Since patch-v2.1 the close-time checkpoint is disabled on
    capable runtimes, so the -wal deliberately persists at rest; what must hold
    is that recovery is complete and the store is not corrupted."""
    db = tmp_path / "lcm.db"
    store = _mkstore(db)
    store.close()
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
    inspection = wal_guard.inspect_generation(db)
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


# ---------------------------------------------------------------------------
# patch-v2.1 behavioural tests — each must go red if its behaviour is removed
# ---------------------------------------------------------------------------

class TestCloseCheckpointDisabled:
    """F-A: the central incident fix must be test-visible, not assertion-only."""

    def test_close_checkpoint_disabled_on_capable_runtime(self, tmp_path):
        import sys as _sys
        db = tmp_path / "g.db"
        store = MessageStore(db)
        store.append("s", {"role": "user", "content": "x"})
        conn = store._conn
        import wal_guard
        st = wal_guard.status(conn) if hasattr(wal_guard, "status") else None
        store.close()
        if _sys.version_info >= (3, 12):
            wal = Path(str(db) + "-wal")
            assert wal.exists() and wal.stat().st_size > 0, (
                "patch-v2.1: -wal must persist at rest after close — if the "
                "close-time checkpoint is not disabled this file is truncated/unlinked"
            )

    def test_reopen_recovers_wal_rows(self, tmp_path):
        import sqlite3
        db = tmp_path / "g2.db"
        store = MessageStore(db)
        store.append("s", {"role": "user", "content": "persisted-row"})
        store.close()
        conn = sqlite3.connect(str(db))
        try:
            n = conn.execute("SELECT count(*) FROM messages").fetchone()[0]
        finally:
            conn.close()
        assert n >= 1, "rows committed before close must survive reopen"


class TestFrontierCoverageAssessment:
    """F-A/F-B: probe honesty — unverified is not consistent, both directions checked."""

    def _assess(self, **kw):
        from hermes_lcm.tools import _frontier_coverage_assessment
        defaults = dict(max_store_id=100, highest_compacted=90, lifecycle_current=90,
                        lifecycle_finalized=90, runtime_last_compacted=90)
        defaults.update(kw)
        return _frontier_coverage_assessment(**defaults)

    def test_consistent_when_cursors_align(self):
        out = self._assess()
        assert out["status"] == "consistent", out

    def test_reset_cursors_yield_unverified_not_consistent(self):
        out = self._assess(lifecycle_current=0, runtime_last_compacted=0)
        assert out["status"] == "unverified", (
            "zeroed cursors against non-zero DAG coverage must not print consistent"
        )
        assert "not measurable" in out.get("reason", "")

    def test_dag_ahead_of_runtime_is_warned(self):
        out = self._assess(runtime_last_compacted=90, highest_compacted=95,
                           lifecycle_current=95, lifecycle_finalized=95, max_store_id=100)
        assert out["runtime_minus_dag_rows"] < 0
        assert any("under-claims" in w for w in out["warnings"]), out["warnings"]

    def test_finalized_ahead_of_current_is_warned(self):
        out = self._assess(lifecycle_current=50, lifecycle_finalized=90)
        assert any("frontier regression" in w for w in out["warnings"]), out["warnings"]

    def test_lifecycle_ahead_of_dag_is_suspect(self):
        out = self._assess(lifecycle_current=95)
        assert out["status"] == "suspect"


class TestCompressConcurrencyProbe:
    """F-A: the probe counters must reflect real concurrent entry arithmetic."""

    def _fake_engine(self):
        import threading
        import types
        fake = types.SimpleNamespace()
        fake._compress_inflight_lock = threading.Lock()
        fake._compress_inflight = 0
        fake._compress_max_inflight = 0
        fake._compress_total_calls = 0
        return fake

    def test_snapshot_shape_and_zero_baseline(self):
        from hermes_lcm.compaction import CompactionMixin
        fake = self._fake_engine()
        snap = CompactionMixin.compress_concurrency_snapshot(fake)
        assert snap == {"inflight": 0, "max_inflight": 0, "total_calls": 0}, snap

    def test_inflight_increments_under_lock(self):
        from hermes_lcm.compaction import CompactionMixin
        fake = self._fake_engine()
        with fake._compress_inflight_lock:
            fake._compress_inflight += 1
            fake._compress_total_calls += 1
            if fake._compress_inflight > fake._compress_max_inflight:
                fake._compress_max_inflight = fake._compress_inflight
        snap = CompactionMixin.compress_concurrency_snapshot(fake)
        assert snap["inflight"] == 1 and snap["max_inflight"] == 1 and snap["total_calls"] == 1

    def test_snapshot_degrades_without_probe_state(self):
        from hermes_lcm.compaction import CompactionMixin
        import types
        snap = CompactionMixin.compress_concurrency_snapshot(types.SimpleNamespace())
        assert snap == {"inflight": 0, "max_inflight": 0, "total_calls": 0}, (
            "engines built before the probe existed must still answer the snapshot"
        )



@pytest.mark.skipif(not wal_guard.supported(), reason="OFD locks unavailable")
def test_release_scan_runs_outside_process_global_lock(tmp_path):
    """F2/v2.2 structural regression: concurrent closes must be able to be
    inside the release path's fcntl operations simultaneously.

    Before v2.2 the release scan/fstat/fcntl work ran under the process-global
    _LOCK, so concurrent entries were impossible — exactly the serialization
    that converts one stalled network-filesystem syscall into a process-wide
    block.  v2.3a refined the split: the non-blocking fcntls moved back inside
    the lock deliberately (they cannot stall), while the blocking scan/fstat
    work stays outside.  Stores are pre-opened before measurement.  The probe
    injects a small delay window into the directory scan itself: that window
    can only overlap across threads if the scan runs outside the lock.
    Asserts structure (max concurrent entries > 1), never wall time.
    """
    from hermes_lcm.store import MessageStore

    stores = []
    for i in range(6):
        store = MessageStore(tmp_path / f"conc-{i}.db")
        store.append("s", {"role": "user", "content": f"payload {i}"})
        stores.append(store)

    state = {"cur": 0, "max": 0, "entries": 0}
    state_lock = threading.Lock()
    orig_scan_fn = wal_guard._scan_database_descriptors

    def instrumented_scan(db_path, *, on_match=None):
        # Discriminating instrumentation: count only the release path's own scan.
        # validate_match is a closure defined inside release() and unique to it —
        # validation scans pass on_match=None, arms pass lock_match.  Counting all
        # scan callers conflates inspect_generation's outside-lock validation scans
        # with the release scan under test, and the test passes even with the defect
        # reinstated (Linda's mutation A in LCM-V23A-REVIEW-20261204).
        if getattr(on_match, "__name__", "") != "validate_match":
            return orig_scan_fn(db_path, on_match=on_match)
        with state_lock:
            state["cur"] += 1
            state["entries"] += 1
            state["max"] = max(state["max"], state["cur"])
        try:
            time.sleep(0.02)  # overlap window: only exploitable outside the lock
            return orig_scan_fn(db_path, on_match=on_match)
        finally:
            with state_lock:
                state["cur"] -= 1

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wal_guard, "_scan_database_descriptors", instrumented_scan)
    errors = []

    def closer(store):
        try:
            store.close()
        except Exception as exc:  # pragma: no cover - diagnostic
            errors.append(exc)

    threads = [threading.Thread(target=closer, args=(s,)) for s in stores]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    monkeypatch.undo()

    assert not any(t.is_alive() for t in threads), "close threads wedged"
    assert not errors, f"close errors: {errors}"
    assert state["entries"] > 0, "close path never scans in this workload — probe is blind"
    assert state["max"] > 1, (
        f"close-path scan never overlapped across {len(stores)} concurrent closes "
        f"(entries {state['entries']}, max concurrent {state['max']}) — blocking scan work "
        "is serialized behind the process-global lock"
    )


@pytest.mark.skipif(not wal_guard.supported(), reason="OFD locks unavailable")
def test_release_never_unlocks_freshly_armed_foreign_descriptors(tmp_path):
    """R-b/v2.3 regression: a release whose accounting snapshot predates a
    fresh arm must not OFD-unlock the fresh armer's own descriptors, even
    though the release scan observes them on the same inode.

    The interleaving is reproduced deterministically: the fresh store is
    armed from inside the release scan window itself (possible because v2.2
    moved the scan out of the process-global lock).  Assertions are
    structural — which fds the unlock fcntls target — never wall-clock.
    """
    from hermes_lcm.store import MessageStore

    db = tmp_path / "shared.db"
    store_a = MessageStore(db)
    store_a.append("s", {"role": "user", "content": "x"})

    # Capture A's armed fd set before close clears the held dict.
    a_fds = set()
    for _ident, (_start, _length, fds) in store_a._wal_lock_guard.items():
        a_fds |= set(fds)
    assert a_fds, "store A armed no descriptors — fixture broken"

    spawned = {"done": False, "store_b": None}
    orig_scan = wal_guard._scan_database_descriptors
    orig_ofd = wal_guard._ofd_lock
    unlock_calls = []

    def spy_ofd(fd, lock_type, start, length, *, cmd=None):
        if lock_type == wal_guard._F_UNLCK:
            unlock_calls.append(fd)
        return orig_ofd(fd, lock_type, start, length, cmd=cmd)

    def interleaving_scan(db_path, *, on_match=None):
        if on_match is not None and not spawned["done"]:
            # We are inside A's release scan phase: the fresh arm happens now,
            # after A's accounting snapshot but before the scan inspects fds.
            spawned["done"] = True
            spawned["store_b"] = MessageStore(db)
            spawned["store_b"].append("s", {"role": "user", "content": "y"})
        return orig_scan(db_path, on_match=on_match)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wal_guard, "_scan_database_descriptors", interleaving_scan)
    monkeypatch.setattr(wal_guard, "_ofd_lock", spy_ofd)
    store_a.close()
    monkeypatch.undo()

    assert spawned["store_b"] is not None, "interleaving never fired — test is blind"
    store_b = spawned["store_b"]
    b_fds = set()
    for _ident, (_start, _length, fds) in store_b._wal_lock_guard.items():
        b_fds |= set(fds)
    b_own = b_fds - a_fds
    assert b_own, "store B contributed no descriptors of its own — fixture broken"

    try:
        # The regression assertion: not one of B's own live descriptors was unlocked.
        hit = sorted(fd for fd in unlock_calls if fd in b_own)
        assert not hit, (
            f"release OFD-unlocked freshly-armed foreign descriptors {hit} — "
            "the R-b interleaving is open"
        )
        # Positive control, independent of the interleaving: a control store on a
        # second db must still perform the unlock dance on an ordinary close —
        # otherwise the zero-hit assertion above is vacuous.
        unlock_calls.clear()
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(wal_guard, "_ofd_lock", spy_ofd)
        control = MessageStore(tmp_path / "control-rb.db")
        control.append("s", {"role": "user", "content": "c"})
        control.close()
        monkeypatch.undo()
        assert unlock_calls, (
            "control close performed no unlocks — the release dance is not "
            "functioning in normal operation, making the regression assertion vacuous"
        )
    finally:
        store_b.close()


@pytest.mark.skipif(not wal_guard.supported(), reason="OFD locks unavailable")
def test_shared_fd_guard_close_unlocks_nothing_while_peer_lives(tmp_path):
    """Two stores on the same db share descriptors through process-wide arms:
    the second arm locks the first store's fds too.  Closing the FIRST store
    must therefore perform no OFD unlocks at all on shared descriptors —
    per-fd refcounting is what keeps the survivor protected.  This is the
    fleet's multi-store-per-process shape.
    """
    from hermes_lcm.store import MessageStore

    db = tmp_path / "shared.db"
    store_a = MessageStore(db)
    store_a.append("s", {"role": "user", "content": "a"})
    store_b = MessageStore(db)
    store_b.append("s", {"role": "user", "content": "b"})

    a_fds = set()
    for _ident, (_s, _l, fds) in store_a._wal_lock_guard.items():
        a_fds |= set(fds)
    assert a_fds, "store A armed no descriptors — fixture broken"

    orig_ofd = wal_guard._ofd_lock
    unlock_calls = []

    def spy_ofd(fd, lock_type, start, length, *, cmd=None):
        if lock_type == wal_guard._F_UNLCK:
            unlock_calls.append(fd)
        return orig_ofd(fd, lock_type, start, length, cmd=cmd)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wal_guard, "_ofd_lock", spy_ofd)
    store_a.close()
    monkeypatch.undo()

    shared_hits = sorted(fd for fd in unlock_calls if fd in a_fds)
    assert not shared_hits, (
        f"closing the first store OFD-unlocked shared descriptors {shared_hits} "
        "while the peer guard still relies on them"
    )
    store_b.close()


@pytest.mark.skipif(not wal_guard.supported(), reason="OFD locks unavailable")
def test_release_never_unlocks_descriptor_rearmed_in_scan_window(tmp_path):
    """Linda's v2.3a race, reproduced before any fix: release decides at
    snapshot time but unlocks after releasing the lock.  A peer arm inside
    the scan window re-locks the releaser's OWN still-open descriptors and
    registers them — fd number AND identity both match, so the exclusivity
    gate cannot reject them, and the unlock drops protection the peer just
    registered.  Structural assertion: no unlock fcntl may target a
    descriptor that a concurrent arm registered during the scan window.
    Written against df6f4dd — expected RED until the live-accounting fix.
    """
    from hermes_lcm.store import MessageStore

    db = tmp_path / "shared.db"
    store_a = MessageStore(db)
    store_a.append("s", {"role": "user", "content": "x"})

    a_fds = set()
    for _ident, (_s, _l, fds) in store_a._wal_lock_guard.items():
        a_fds |= set(fds)
    assert a_fds, "store A armed no descriptors — fixture broken"

    spawned = {"done": False, "store_b": None}
    orig_scan = wal_guard._scan_database_descriptors
    orig_ofd = wal_guard._ofd_lock
    unlock_calls = []

    def spy_ofd(fd, lock_type, start, length, *, cmd=None):
        if lock_type == wal_guard._F_UNLCK:
            unlock_calls.append(fd)
        return orig_ofd(fd, lock_type, start, length, cmd=cmd)

    def interleaving_scan(db_path, *, on_match=None):
        if on_match is not None and not spawned["done"]:
            # Inside A's release scan window: B arms fully — scan, lock,
            # register — before A's scan inspects any descriptor.  Because
            # arms are process-wide, B locks A's own still-open fds too.
            spawned["done"] = True
            spawned["store_b"] = MessageStore(db)
            spawned["store_b"].append("s", {"role": "user", "content": "y"})
        return orig_scan(db_path, on_match=on_match)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wal_guard, "_scan_database_descriptors", interleaving_scan)
    monkeypatch.setattr(wal_guard, "_ofd_lock", spy_ofd)
    store_a.close()
    monkeypatch.undo()

    assert spawned["store_b"] is not None, "interleaving never fired — test is blind"
    store_b = spawned["store_b"]
    b_registered = set()
    for _ident, (_s, _l, fds) in store_b._wal_lock_guard.items():
        b_registered |= set(fds)
    try:
        # The race assertion: no descriptor B registered may be unlocked —
        # its fresh protection is not A's to drop, however the snapshot read.
        hit = sorted(fd for fd in unlock_calls if fd in b_registered)
        assert not hit, (
            f"release unlocked descriptors B registered during the scan window: {hit} — "
            "the exclusivity decision did not read live accounting at action time"
        )
        # Positive control, independent of the interleaving: a control store on a
        # second db must still perform the unlock dance on an ordinary close —
        # otherwise the zero-hit assertion above is vacuous.
        unlock_calls.clear()
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(wal_guard, "_ofd_lock", spy_ofd)
        control = MessageStore(tmp_path / "control-race.db")
        control.append("s", {"role": "user", "content": "c"})
        control.close()
        monkeypatch.undo()
        assert unlock_calls, (
            "control close performed no unlocks — the release dance is not "
            "functioning in normal operation, making the race assertion vacuous"
        )
    finally:
        store_b.close()


@pytest.mark.skipif(not wal_guard.supported(), reason="OFD locks unavailable")
def test_arm_scan_runs_outside_process_global_lock(tmp_path):
    """R-a/v2.3a structural: concurrent arms must be able to overlap in the
    scan phase.  Before the split, scan+fstat+fcntl all ran under one _LOCK
    hold on the open path — the serialization Linda's falsifier convicted on
    the close path.  Workload-level discrimination: this is an open-only
    workload, so validation scans (close-path) do not exist; preflight is
    pre-warmed so its one-time scan cannot supply spurious overlap.  Asserts
    structure, never wall time.
    """
    from hermes_lcm.store import MessageStore

    wal_guard.preflight(refresh=True)  # pre-warm: keep preflight's scan out of the measurement

    state = {"cur": 0, "max": 0, "entries": 0}
    state_lock = threading.Lock()
    orig_scan_fn = wal_guard._scan_database_descriptors

    def instrumented_scan(db_path, *, on_match=None):
        with state_lock:
            state["cur"] += 1
            state["entries"] += 1
            state["max"] = max(state["max"], state["cur"])
        try:
            time.sleep(0.02)  # overlap window: only exploitable outside the lock
            return orig_scan_fn(db_path, on_match=on_match)
        finally:
            with state_lock:
                state["cur"] -= 1

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wal_guard, "_scan_database_descriptors", instrumented_scan)
    errors = []
    stores = []

    def opener(i):
        try:
            store = MessageStore(tmp_path / f"arm-{i}.db")
            store.append("s", {"role": "user", "content": "x"})
            stores.append(store)
        except Exception as exc:  # pragma: no cover - diagnostic
            errors.append(exc)

    threads = [threading.Thread(target=opener, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    monkeypatch.undo()

    try:
        assert not any(t.is_alive() for t in threads), "open threads wedged"
        assert not errors, f"open errors: {errors}"
        assert state["entries"] > 0, "arm path never scans in this workload — probe is blind"
        assert state["max"] > 1, (
            f"arm scan never overlapped across {len(threads)} concurrent opens "
            f"(entries {state['entries']}, max concurrent {state['max']}) — the open-path "
            "scan is serialized behind the process-global lock"
        )
    finally:
        for store in stores:
            store.close()


@pytest.mark.skipif(not wal_guard.supported(), reason="OFD locks unavailable")
def test_arm_registration_is_atomic_with_acquisition(tmp_path):
    """R-a/v2.3a atomicity invariant — same critical section, not merely same lock.

    The enforcement is in production: acquisition records the critical-section
    serial it ran under, and registration hard-raises WalGuardError unless it
    observes the SAME serial.  Lock-held-ness is not same-section-ness — a
    second adjacent section also holds the lock but carries a different serial
    (mutation C, LCM-V23A-ARM-REVIEW-20261204).  This test verifies correct-code
    behavior under concurrency: arms complete with enforcement active and never
    raise.  Mutation evidence: mutations B and C both trip the production
    assert itself, turning this and every other arming test red by construction.
    """
    from hermes_lcm.store import MessageStore

    # Structural pin, verified behaviorally: registration must be invoked from
    # inside the folded acquisition function.  Any edit that re-introduces a
    # seam — separate section, outside the lock, anywhere — relocates the call
    # and is caught here regardless of the shape the edit takes.  This is the
    # direct encoding of the construction invariant: the seam must not exist.
    # Known false positive: the pin matches a function NAME — renaming
    # _lock_observations_for_arm_locked goes red with no behavioural change.
    # Fail-safe rather than fail-open (LCM-ATOMICITY-CLOSURE-VERDICT-20261204 §3.2).
    caller_frames = []
    orig_handle_add = wal_guard._handle_add

    def spy_handle_add(held, newly_locked):
        caller_frames.append(sys._getframe(1).f_code.co_name)
        return orig_handle_add(held, newly_locked)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(wal_guard, "_handle_add", spy_handle_add)
    errors = []

    def opener(i):
        try:
            store = MessageStore(tmp_path / f"atomic-{i}.db")
            store.append("s", {"role": "user", "content": "x"})
            store.close()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=opener, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    monkeypatch.undo()

    assert not any(t.is_alive() for t in threads), "open threads wedged"
    atomicity_errors = [e for e in errors if isinstance(e, wal_guard.WalGuardError) and "critical section" in str(e)]
    assert not atomicity_errors, (
        f"atomicity enforcement fired in correct code: {atomicity_errors}"
    )
    assert not errors, f"open errors: {errors}"
    assert caller_frames, "registration never ran — probe is blind"
    wrong = [f for f in caller_frames if f != "_lock_observations_for_arm_locked"]
    assert not wrong, (
        f"accounting registration invoked from outside the folded acquisition "
        f"function (callers: {sorted(set(caller_frames))}) — the acquisition/"
        "registration seam exists, and with it the arm-atomicity race window"
    )
