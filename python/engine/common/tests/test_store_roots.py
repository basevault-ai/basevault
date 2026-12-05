"""The {chats,jobs}_root resolver: the app falls back to the real store;
any non-app process without an explicit override fails loud (never silently
writes prod)."""
from __future__ import annotations

from pathlib import Path

import pytest

from engine.common import store_roots
from engine import shareable
from engine.common import session
from engine.common.store_roots import ProdStoreLeak

_RESOLVERS = [
    (store_roots.chats_root, "BASEVAULT_CHATS_ROOT", "chats"),
    (store_roots.jobs_root, "BASEVAULT_JOBS_ROOT", "jobs"),
    (shareable._shareable_root, "BASEVAULT_SHAREABLE_ROOT", "shareable"),
]


@pytest.mark.parametrize("fn,override_var,leaf", _RESOLVERS)
def test_app_falls_back_to_real_store(monkeypatch, fn, override_var, leaf):
    """Only the app (agent=app) resolves the real ~/.basevault store with no
    override."""
    monkeypatch.delenv(override_var, raising=False)
    monkeypatch.setenv("BASEVAULT_AGENT", "app")
    assert fn() == Path.home() / ".basevault" / leaf


@pytest.mark.parametrize("fn,override_var,leaf", _RESOLVERS)
@pytest.mark.parametrize("agent", ["experiment", None])
def test_non_app_without_override_fails_loud(monkeypatch, fn, override_var, leaf, agent):
    """A non-app process (experiment, or agent unset) with no override must
    error rather than fall back to the user's real store — the write-side guard
    the -dev collapse removed."""
    monkeypatch.delenv(override_var, raising=False)
    if agent is None:
        monkeypatch.delenv("BASEVAULT_AGENT", raising=False)
    else:
        monkeypatch.setenv("BASEVAULT_AGENT", agent)
    with pytest.raises(ProdStoreLeak):
        fn()


@pytest.mark.parametrize("fn,override_var,leaf", _RESOLVERS)
@pytest.mark.parametrize("agent", ["app", "experiment", None])
def test_explicit_override_always_wins(monkeypatch, fn, override_var, leaf, agent):
    """An explicit override is honored (and expands ~) regardless of agent —
    this is how tests/eval/scripts/CLI-sessions self-home."""
    if agent is None:
        monkeypatch.delenv("BASEVAULT_AGENT", raising=False)
    else:
        monkeypatch.setenv("BASEVAULT_AGENT", agent)
    monkeypatch.setenv(override_var, "~/somewhere/else")
    assert fn() == Path.home() / "somewhere" / "else"


def test_each_pipeline_job_type_has_its_own_run_folder(monkeypatch, tmp_path):
    """A pipeline run lives at jobs/<job type>/<run id>, and lookup by id
    finds it in whichever type folder holds it."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path))
    for i, job_type in enumerate(store_roots.PIPELINE_JOB_TYPES):
        run_id = f"2026-12-01T00-00-0{i}Z-abcd"
        d = store_roots.run_dir_for(job_type, run_id)
        assert d == tmp_path / job_type / run_id
        d.mkdir(parents=True)
        assert store_roots.find_run_dir(run_id) == d
    assert sorted(p.parent.name for p in store_roots.all_run_dirs()) == sorted(
        store_roots.PIPELINE_JOB_TYPES)


def test_record_folders_and_flat_logs_are_not_run_dirs(monkeypatch, tmp_path):
    """The attestation/prewarm record folders share jobs/ but hold no run
    dirs, and a run left flat in the old logs/ folder is never found."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    (tmp_path / "jobs" / "attestation" / "2026-12-01T00-00-00Z-attn").mkdir(parents=True)
    (tmp_path / "logs" / "2026-12-01T00-00-00Z-flat").mkdir(parents=True)
    assert store_roots.all_run_dirs() == []
    assert store_roots.find_run_dir("2026-12-01T00-00-00Z-attn") is None
    assert store_roots.find_run_dir("2026-12-01T00-00-00Z-flat") is None


@pytest.mark.parametrize("bad", ["", ".", "..", "../x", "a/b", "/etc", "x\\y", "x\0y"])
def test_a_run_id_that_is_not_a_plain_name_never_resolves(monkeypatch, tmp_path, bad):
    """A path-shaped id must not find a run-shaped folder outside its type
    folder (the reviewer's case: one sits right beside the jobs root), and a
    caller that would build such a dir is refused."""
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path / "jobs"))
    (tmp_path / "jobs" / "ingestion-fast").mkdir(parents=True)
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "config.json").write_text("{}")
    assert store_roots.find_run_dir(bad) is None
    assert store_roots.find_run_dir("../../precious") is None
    assert store_roots.find_run_dir(str(outside)) is None
    with pytest.raises(ValueError):
        store_roots.run_dir_for("ingestion-fast", bad)
    with pytest.raises(ValueError):
        store_roots.run_dir_for(bad, "2026-12-01T00-00-00Z-abcd")
    assert (outside / "config.json").exists()


@pytest.fixture
def fresh_session(monkeypatch, tmp_path):
    """A process that has not made its session dir yet, with HOME in tmp so
    even the app's real-folder default lands there."""
    monkeypatch.setattr(session, "_session_dir", None)
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("BASEVAULT_SESSION_DIR", "BASEVAULT_SESSIONS_ROOT"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@pytest.mark.parametrize("agent", ["experiment", None])
def test_a_non_app_session_without_a_root_fails_loud_and_logs_nothing(
        monkeypatch, fresh_session, agent):
    if agent is None:
        monkeypatch.delenv("BASEVAULT_AGENT", raising=False)
    else:
        monkeypatch.setenv("BASEVAULT_AGENT", agent)
    with pytest.raises(ProdStoreLeak):
        session.get_session_dir()
    session.session_log("a line")
    assert not (fresh_session / ".basevault").exists()


def test_the_app_session_lands_in_the_real_sessions_folder(monkeypatch, fresh_session):
    monkeypatch.setenv("BASEVAULT_AGENT", "app")
    session.session_log("a line")
    (d,) = (fresh_session / ".basevault" / "sessions").iterdir()
    assert (d / "app.log").read_text().endswith("\ta line\n")


def test_a_sessions_root_or_an_exact_session_dir_wins(monkeypatch, fresh_session):
    monkeypatch.setenv("BASEVAULT_SESSIONS_ROOT", str(fresh_session / "roots"))
    assert session.get_session_dir().parent == fresh_session / "roots"
    monkeypatch.setattr(session, "_session_dir", None)
    monkeypatch.setenv("BASEVAULT_SESSION_DIR", str(fresh_session / "exact"))
    assert session.get_session_dir() == fresh_session / "exact"
