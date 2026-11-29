"""Regression tests for the ``clone_for_agent()`` startup-cost defect.

Hermes asks the plugin's process-wide context engine for a per-agent runtime on
every lane it starts. ``clone_for_agent()`` constructs a whole new
``LCMEngine``, and each construction re-ran that engine's storage preparation:
DDL, versioned migrations, FTS trigger installation, FTS structural counts, and
the full-table backfill

    UPDATE messages SET ingested_at = timestamp WHERE ingested_at IS NULL

That statement alone costs ~2.5s on an 811k-row, 1.9 GB store *even when it
changes zero rows*, plus ~0.24s of FTS structural counts — measured at ~2.7s
and six file descriptors per lane. On a real gateway, lanes are created
concurrently while the process is writing to that same file, and lanes were
being refused with ``sqlite3.OperationalError`` and silently downgraded to the
built-in compressor with no LCM memory at all.

Two connection-sharing designs were built and measured against a real 1.9 GB
store before being rejected:

* handing every clone the parent's single ``sqlite3.Connection`` — fails,
  because ``with conn:`` issues BEGIN/COMMIT on a shared handle; 12 concurrent
  lanes produced one ``SystemError`` from ``sqlite3.Connection.__exit__`` plus
  ``database is locked`` failures the pre-fix code did not have;
* pooling one connection set per thread — fails on this host, because the
  gateway runs lanes on freshly created threads (116 distinct lane threads in
  one seat's log), so the pool grows per lane exactly like the defect.

So connections stay per-lane and the one-time preparation work is what gets
shared. These tests pin that contract:

1. A clone skips preparation this process already performed.
2. Cloning no longer repeats the full-table backfill or the FTS counts.
3. Concurrent clones off one engine neither raise nor re-prepare.
4. Each clone still gets its own connections and its own runtime state.
5. A database this process has NOT prepared is still prepared on open.
6. A failed clone is recorded and logged, not silent.
"""

import copy
import logging
import os
import sqlite3
import threading

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store import MessageStore

try:  # The fix's new surface; absent on the pre-fix tree.
    import hermes_lcm.storage_prepare_cache as prepare_cache
except ImportError:  # pragma: no cover - pre-fix tree only
    prepare_cache = None

try:  # The fix's new surface; absent on the pre-fix tree.
    from hermes_lcm.engine import CLONE_REFUSAL_LEDGER
except ImportError:  # pragma: no cover - pre-fix tree only
    CLONE_REFUSAL_LEDGER = None


def _require_prepare_cache():
    """Fail with a behavioural message instead of an import error."""
    assert prepare_cache is not None, (
        "hermes_lcm.storage_prepare_cache is missing: clone_for_agent() still "
        "re-runs full database preparation on every lane"
    )
    return prepare_cache


@pytest.fixture(autouse=True)
def _isolate_prepare_cache():
    """Each test starts and ends with an empty preparation cache."""
    if prepare_cache is not None:
        prepare_cache.reset_prepared_databases()
    yield
    if prepare_cache is not None:
        prepare_cache.reset_prepared_databases()


def _make_engine(tmp_path, name="lcm-clone.db"):
    config = LCMConfig(database_path=str(tmp_path / name))
    return LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))


class TestCloneSkipsRepeatedPreparation:
    def test_first_open_prepares_and_marks_the_database(self, tmp_path):
        """The first open must prepare; the marker is what later lanes trust."""
        cache = _require_prepare_cache()
        db = tmp_path / "lcm-prepare-marks.db"
        assert cache.is_prepared(db) is False

        prototype = _make_engine(tmp_path, "lcm-prepare-marks.db")
        try:
            assert cache.is_prepared(prototype._store.db_path) is True
            assert cache.prepared_database_count() == 1
        finally:
            prototype.shutdown()

    def test_clone_skips_message_store_preparation(self, tmp_path):
        """Cloning must not re-run MessageStore's preparation path.

        Asserts on the observable effect — that the expensive idempotent SQL is
        not reissued — rather than on a private flag.
        """
        prototype = _make_engine(tmp_path, "lcm-clone-prepare.db")
        clones = []
        try:
            statements = []
            real_init_db = MessageStore._init_db

            def recording_init_db(store_self, **kwargs):
                statements.append(dict(kwargs))
                return real_init_db(store_self, **kwargs)

            MessageStore._init_db = recording_init_db
            try:
                for _ in range(5):
                    clones.append(prototype.clone_for_agent())
            finally:
                MessageStore._init_db = real_init_db

            assert len(statements) == 5, "expected one open per clone"
            assert all(s.get("skip_prepare") for s in statements), (
                "clone_for_agent() re-ran full database preparation "
                f"{sum(1 for s in statements if not s.get('skip_prepare'))} time(s); "
                "the full-table ingested_at backfill costs seconds per lane"
            )
        finally:
            for clone in clones:
                clone.shutdown()
            prototype.shutdown()

    def test_unprepared_database_is_still_prepared_on_open(self, tmp_path):
        """The fast path must never apply to a database this process never prepared."""
        cache = _require_prepare_cache()
        db = tmp_path / "lcm-unprepared.db"
        first = _make_engine(tmp_path, "lcm-unprepared.db")
        first.shutdown()
        cache.reset_prepared_databases()

        assert cache.is_prepared(db) is False
        reopened = _make_engine(tmp_path, "lcm-unprepared.db")
        try:
            assert cache.is_prepared(reopened._store.db_path) is True
            # Prepared means fully usable, not merely connectable.
            assert reopened._store.get_session_count("anything") == 0
            rows = reopened._store.connection.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()
            assert rows[0] == 0
        finally:
            reopened.shutdown()

    def test_replaced_database_file_is_prepared_again(self, tmp_path):
        """A rebuilt/replaced database must not inherit the old prepared marker."""
        cache = _require_prepare_cache()
        db = tmp_path / "lcm-replaced.db"
        prototype = _make_engine(tmp_path, "lcm-replaced.db")
        prototype.shutdown()

        assert cache.is_prepared(db) is True
        os.unlink(db)
        # The marker keys on file identity, so a new file is not "prepared".
        assert cache.is_prepared(db) is False


class TestConcurrentClones:
    def test_concurrent_clones_do_not_raise(self, tmp_path):
        """Many lanes asking one engine for a runtime at once must all succeed.

        This is the shape of the production failure: concurrent lane creation
        against one shared plugin engine.
        """
        prototype = _make_engine(tmp_path, "lcm-concurrent-clone.db")
        lane_count = 12
        barrier = threading.Barrier(lane_count)
        clones = []
        errors = []
        lock = threading.Lock()

        def make_lane(index):
            try:
                barrier.wait(timeout=30)
                clone = prototype.clone_for_agent()
                clone.on_session_start(
                    f"lane-session-{index}",
                    platform="probe",
                    conversation_id=f"lane-conversation-{index}",
                )
                clone.on_session_end(
                    f"lane-session-{index}",
                    [{"role": "user", "content": f"lane {index} turn"}],
                )
                with lock:
                    clones.append(clone)
            except Exception as exc:  # noqa: BLE001 - asserted below
                with lock:
                    errors.append((index, f"{type(exc).__name__}: {exc}"))

        try:
            threads = [
                threading.Thread(target=make_lane, args=(i,), name=f"lane-{i}")
                for i in range(lane_count)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=120)

            assert errors == [], (
                f"{len(errors)} of {lane_count} concurrent clones failed; this is "
                f"exactly the production failure shape: {errors[:3]}"
            )
            assert len(clones) == lane_count
            # Every clone got its own runtime state and its own connection.
            assert len({id(clone._store) for clone in clones}) == lane_count
            assert len({clone._session_id for clone in clones}) == lane_count
        finally:
            for clone in clones:
                clone.shutdown()
            prototype.shutdown()

    def test_concurrent_clones_prepare_the_database_once(self, tmp_path):
        """Preparation is process-scoped, so concurrent lanes share one pass."""
        cache = _require_prepare_cache()
        db = tmp_path / "lcm-concurrent-prepare.db"
        prototype = _make_engine(tmp_path, "lcm-concurrent-prepare.db")
        clones = []
        errors = []
        lock = threading.Lock()
        barrier = threading.Barrier(8)
        try:
            def lane():
                try:
                    barrier.wait(timeout=30)
                    clone = prototype.clone_for_agent()
                    with lock:
                        clones.append(clone)
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        errors.append(f"{type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=lane) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=120)

            assert errors == []
            assert len(clones) == 8
            # Exactly one prepared-database entry for the single database.
            assert cache.prepared_database_count() == 1
            assert cache.is_prepared(db) is True
        finally:
            for clone in clones:
                clone.shutdown()
            prototype.shutdown()


class TestCloneRuntimeIsolation:
    def test_clone_keeps_independent_session_state(self, tmp_path):
        """Per-lane runtime state must stay per-lane."""
        prototype = _make_engine(tmp_path, "lcm-clone-isolation.db")
        clones = []
        try:
            first = prototype.clone_for_agent()
            second = prototype.clone_for_agent()
            clones = [first, second]

            first.on_session_start(
                "alpha-session",
                platform="alpha",
                conversation_id="agent:main:alpha:dm:1",
            )
            second.on_session_start(
                "beta-session",
                platform="beta",
                conversation_id="agent:main:beta:dm:2",
            )

            assert first._session_id == "alpha-session"
            assert second._session_id == "beta-session"
            assert prototype._session_id == ""
            # Separate stores (separate connections), same durable database.
            assert first._store is not second._store
            assert first._store.db_path == second._store.db_path

            first.on_session_end(
                "alpha-session", [{"role": "user", "content": "alpha question"}]
            )
            second.on_session_end(
                "beta-session", [{"role": "user", "content": "beta question"}]
            )

            # Both lanes wrote to the one shared durable store.
            alpha_rows = prototype._store.get_session_messages("alpha-session")
            beta_rows = prototype._store.get_session_messages("beta-session")
            assert [row["content"] for row in alpha_rows] == ["alpha question"]
            assert [row["content"] for row in beta_rows] == ["beta question"]
        finally:
            for clone in clones:
                clone.shutdown()
            prototype.shutdown()

    def test_clone_update_model_does_not_mutate_parent(self, tmp_path):
        """The upstream rationale: a child's update_model() must not leak up."""
        prototype = _make_engine(tmp_path, "lcm-clone-model.db")
        clone = None
        try:
            prototype.update_model(
                model="parent-model",
                context_length=200_000,
                provider="parent-provider",
                base_url="https://parent.invalid/v1",
                api_key="parent-key",
                api_mode="chat",
            )
            clone = prototype.clone_for_agent()
            clone.update_model(
                model="child-model",
                context_length=400_000,
                provider="child-provider",
                base_url="https://child.invalid/v1",
                api_key="child-key",
                api_mode="responses",
            )

            assert prototype.model == "parent-model"
            assert prototype.context_length == 200_000
            assert prototype.provider == "parent-provider"
            assert prototype.api_key == "parent-key"
            assert prototype.api_mode == "chat"

            assert clone.model == "child-model"
            assert clone.context_length == 400_000
            assert clone.provider == "child-provider"
        finally:
            prototype.shutdown()
            if clone is not None:
                clone.shutdown()

    def test_lane_shutdown_does_not_disturb_sibling_lanes(self, tmp_path):
        """One lane finishing must not break a sibling's connection."""
        prototype = _make_engine(tmp_path, "lcm-clone-lifecycle.db")
        survivor = None
        try:
            leaving = prototype.clone_for_agent()
            survivor = prototype.clone_for_agent()

            leaving.shutdown()

            assert prototype._store.connection is not None
            assert survivor._store.connection is not None
            assert prototype._store.get_session_count("anything") == 0

            survivor.on_session_start(
                "survivor-session",
                platform="probe",
                conversation_id="survivor-conversation",
            )
            survivor.on_session_end(
                "survivor-session",
                [{"role": "user", "content": "survivor turn"}],
            )
            rows = prototype._store.get_session_messages("survivor-session")
            assert [row["content"] for row in rows] == ["survivor turn"]
        finally:
            if survivor is not None:
                survivor.shutdown()
            prototype.shutdown()

    def test_deepcopy_keeps_the_same_runtime_contract(self, tmp_path):
        """``copy.deepcopy`` is the host's other copy path; same rules apply."""
        prototype = _make_engine(tmp_path, "lcm-clone-deepcopy.db")
        clone = None
        try:
            clone = copy.deepcopy(prototype)
            assert clone._store is not prototype._store
            assert clone._store.db_path == prototype._store.db_path
            assert clone._session_id == ""
            # And it did not re-prepare the database.
            cache = _require_prepare_cache()
            assert cache.prepared_database_count() == 1
        finally:
            if clone is not None:
                clone.shutdown()
            prototype.shutdown()


class TestCloneRefusalIsLoud:
    def test_refused_clone_is_recorded_and_logged(self, tmp_path, caplog):
        """A failed clone must be visible from LCM, not only one host WARNING."""
        prototype = _make_engine(tmp_path, "lcm-clone-refusal.db")
        assert CLONE_REFUSAL_LEDGER is not None, (
            "CLONE_REFUSAL_LEDGER is missing: a refused clone is silent"
        )
        CLONE_REFUSAL_LEDGER.reset()
        try:
            real_init = LCMEngine._clone_for_agent_unchecked

            def explode(self):
                raise sqlite3.OperationalError("disk I/O error")

            LCMEngine._clone_for_agent_unchecked = explode
            try:
                with caplog.at_level(logging.ERROR):
                    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
                        prototype.clone_for_agent()
            finally:
                LCMEngine._clone_for_agent_unchecked = real_init

            snapshot = CLONE_REFUSAL_LEDGER.snapshot()
            assert snapshot["degraded"] is True
            assert snapshot["refused_lane_count"] == 1
            assert snapshot["last_error_kind"] == "OperationalError"
            assert "disk I/O error" in snapshot["last_error"]

            # A refused lane is an ERROR in the logs, not a WARNING.
            assert any(
                "WITHOUT LCM memory" in record.getMessage()
                for record in caplog.records
                if record.levelname == "ERROR"
            ), "clone refusal must be logged loudly"

            # And it is reachable from the engine's own status surface.
            status = prototype.get_status()
            assert status["clone_refusals"]["degraded"] is True
            assert status["clone_refusals"]["refused_lane_count"] == 1
        finally:
            CLONE_REFUSAL_LEDGER.reset()
            prototype.shutdown()

    def test_successful_clone_reports_no_refusals(self, tmp_path):
        prototype = _make_engine(tmp_path, "lcm-clone-status.db")
        clone = None
        assert CLONE_REFUSAL_LEDGER is not None, (
            "CLONE_REFUSAL_LEDGER is missing: a refused clone is silent"
        )
        assert CLONE_REFUSAL_LEDGER is not None, (
            "CLONE_REFUSAL_LEDGER is missing: clone refusal is not reported"
        )
        CLONE_REFUSAL_LEDGER.reset()
        try:
            clone = prototype.clone_for_agent()
            status = prototype.get_status()
            assert status["clone_refusals"]["degraded"] is False
            assert status["clone_refusals"]["refused_lane_count"] == 0
        finally:
            if clone is not None:
                clone.shutdown()
            CLONE_REFUSAL_LEDGER.reset()
            prototype.shutdown()


class TestPrepareCacheContract:
    def test_ensure_prepared_once_runs_once(self, tmp_path):
        cache = _require_prepare_cache()
        calls = []
        assert (
            cache.ensure_prepared_once(tmp_path / "x.db", lambda: calls.append(1))
            is True
        )
        assert (
            cache.ensure_prepared_once(tmp_path / "x.db", lambda: calls.append(1))
            is False
        )
        assert calls == [1]

    def test_failed_preparation_is_not_cached_as_success(self, tmp_path):
        cache = _require_prepare_cache()
        db = tmp_path / "failing.db"

        def explode():
            raise RuntimeError("preparation failed")

        with pytest.raises(RuntimeError):
            cache.ensure_prepared_once(db, explode)
        assert cache.is_prepared(db) is False

    def test_reset_clears_every_entry(self, tmp_path):
        cache = _require_prepare_cache()
        cache.mark_prepared(tmp_path / "a.db")
        cache.mark_prepared(tmp_path / "b.db")
        assert cache.prepared_database_count() == 2
        cache.reset_prepared_databases()
        assert cache.prepared_database_count() == 0
