"""Unit tests for the verb layer: config defaults, pid extraction,
ledger-driven pause/stop/status against tmp stores, and the load
chain's argv construction (subprocess mocked — no pipeline runs)."""
from __future__ import annotations

import json
import os
import signal


from cli import verbs
from engine import job_ledger
from engine.job_ledger import JobState


def _write_config(tmp_path, **kwargs):
    (tmp_path / "config.json").write_text(json.dumps(kwargs), encoding="utf-8")


def _register_job(job_id, kind="ingestion-fast", files=("f.md",)):
    job_ledger.record_job_start(job_id, kind, files=list(files))


def _write_cycle_start(jobs_root, job_id, pid, kind="ingestion-fast"):
    run_dir = jobs_root / kind / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "llm-calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "cycle_start", "pid": pid}) + "\n")
    return run_dir


class TestDefaults:
    def test_default_mode_from_app_config(self, tmp_path):
        _write_config(tmp_path, mode="local")
        assert verbs.default_mode() == "local"

    def test_default_mode_falls_back_to_tee(self, tmp_path):
        assert verbs.default_mode() == "tee"

    def test_run_dirs_live_under_the_jobs_root_override(self, tmp_path):
        assert (verbs.run_dir_for("ingestion-fast", "job-a")
                == tmp_path / "jobs" / "ingestion-fast" / "job-a")


class TestRunPid:
    def test_latest_cycle_start_wins(self, tmp_path):
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-a", 111)
        with (run_dir / "llm-calls.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "cycle_start", "pid": 222}) + "\n")
        assert verbs._run_pid(run_dir) == 222

    def test_missing_jsonl_is_none(self, tmp_path):
        assert verbs._run_pid(tmp_path / "jobs" / "nope") is None


class TestLoad:
    def test_missing_file_exits_2(self, tmp_path, capsys):
        assert verbs.load([str(tmp_path / "absent.md")]) == 2
        assert "no such file" in capsys.readouterr().err

    def test_chains_fast_then_full(self, tmp_path, monkeypatch):
        src = tmp_path / "note.md"
        src.write_text("hello", encoding="utf-8")
        calls = []

        def fake_stream(argv, extra_env=None, procs=None):
            calls.append(argv)
            return 0, {"stage": "done", "run_name": "r"}

        monkeypatch.setattr(verbs, "_stream_runner", fake_stream)
        assert verbs.load([str(src)], mode="tee") == 0
        jobs = [argv[argv.index("--job") + 1] for argv in calls]
        assert jobs == ["ingestion-fast", "ingestion-full"]
        for argv in calls:
            assert argv[argv.index("--mode") + 1] == "tee"
            assert str(src) in argv

    def test_fast_failure_stops_chain(self, tmp_path, monkeypatch):
        src = tmp_path / "note.md"
        src.write_text("hello", encoding="utf-8")
        calls = []

        def fake_stream(argv, extra_env=None, procs=None):
            calls.append(argv)
            return 1, {"stage": "error", "message": "boom"}

        monkeypatch.setattr(verbs, "_stream_runner", fake_stream)
        assert verbs.load([str(src)]) == 1
        assert len(calls) == 1  # full never spawned after fast failed

    def test_subject_forwarded_when_given(self, tmp_path, monkeypatch):
        src = tmp_path / "note.md"
        src.write_text("hello", encoding="utf-8")
        calls = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None: (calls.append(argv), (0, None))[1])
        verbs.load([str(src)], subject="Ada")
        assert all(argv[argv.index("--subject") + 1] == "Ada"
                   for argv in calls)

    def _capture(self, monkeypatch):
        calls: list = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
            (calls.append(argv), (0, {"stage": "done", "run_name": "r"}))[1])
        monkeypatch.setattr(verbs, "_consolidate_ready", lambda *a, **k: 0)
        return calls

    def test_multi_file_runs_one_job_pair_per_file(self, tmp_path, monkeypatch):
        a = tmp_path / "a.md"; a.write_text("x", encoding="utf-8")
        b = tmp_path / "b.md"; b.write_text("y", encoding="utf-8")
        calls = self._capture(monkeypatch)
        assert verbs.load([str(a), str(b)], mode="tee") == 0
        # fast+full PER FILE, and each call is scoped to a SINGLE --paths (so
        # single_file_job=True → per-file synthesis gets written)
        jobs = [argv[argv.index("--job") + 1] for argv in calls]
        assert jobs == ["ingestion-fast", "ingestion-full"] * 2
        for argv in calls:
            i = argv.index("--paths")
            assert argv[i + 1] in (str(a), str(b))
            assert argv[i + 2] == "--mode"          # exactly one path, not a batch

    def test_directory_expands_to_per_file_jobs(self, tmp_path, monkeypatch):
        d = tmp_path / "notes"; d.mkdir()
        (d / "one.md").write_text("x", encoding="utf-8")
        (d / "two.txt").write_text("y", encoding="utf-8")
        (d / ".hidden.md").write_text("z", encoding="utf-8")   # dotfile → skipped
        (d / "skip.html").write_text("h", encoding="utf-8")    # excluded ext
        calls = self._capture(monkeypatch)
        assert verbs.load([str(d)]) == 0
        loaded = {argv[argv.index("--paths") + 1] for argv in calls}
        assert loaded == {str(d / "one.md"), str(d / "two.txt")}

    def test_missing_path_exits_2(self, tmp_path, capsys):
        assert verbs.load([str(tmp_path / "absent.md")]) == 2
        assert "no such file or directory" in capsys.readouterr().err


class TestReloadFrom:
    def test_missing_source_exits_2(self, tmp_path, capsys):
        assert verbs.reload_from(
            str(tmp_path / "t.txt"), str(tmp_path / "absent.txt")) == 2
        assert "no such file" in capsys.readouterr().err

    def test_unloaded_target_exits_2(self, tmp_path, capsys):
        src = tmp_path / "v2.txt"
        src.write_text("new", encoding="utf-8")
        target = tmp_path / "work" / "f1.txt"
        target.parent.mkdir()
        target.write_text("old", encoding="utf-8")
        assert verbs.reload_from(str(target), str(src)) == 2
        assert "not a loaded file" in capsys.readouterr().err

    def test_overwrites_in_place_and_reloads_same_path(self, tmp_path,
                                                       monkeypatch):
        from engine import vault
        src = tmp_path / "v2.txt"
        src.write_text("new-content", encoding="utf-8")
        target = tmp_path / "work" / "f1.txt"
        target.parent.mkdir()
        target.write_text("old-content", encoding="utf-8")
        # register the target as an already-loaded file (same resolved path
        # reload_from checks against)
        (vault.file_state_dir(str(target.resolve())) / "stages").mkdir()
        loaded = {}
        monkeypatch.setattr(
            verbs, "load",
            lambda paths, mode=None, subject=None, procs=None:
                loaded.update(paths=paths, mode=mode) or 0)
        assert verbs.reload_from(str(target), str(src), mode="tee") == 0
        assert target.read_text(encoding="utf-8") == "new-content"
        assert loaded["paths"] == [str(target.resolve())]
        assert loaded["mode"] == "tee"


class TestWait:
    def test_settled_when_idle_and_no_ready_sets(self, monkeypatch):
        # _no_ready_sets fixture already stubs _ready_sets → []
        monkeypatch.setattr(verbs, "_inflight_jobs", lambda: [])
        assert verbs.wait() == 0

    def test_drives_due_consolidation_then_settles(self, monkeypatch):
        monkeypatch.setattr(verbs, "_inflight_jobs", lambda: [])
        # ready once, then cleared — models should_consolidate flipping False
        # once the driven consolidation completes.
        seq = [["vault"], []]
        monkeypatch.setattr(verbs, "_ready_sets",
                            lambda: seq.pop(0) if seq else [])
        drove = []
        monkeypatch.setattr(
            verbs, "_drive_consolidation",
            lambda sets, mode, subject=None, procs=None: drove.append(sets) or 0)
        assert verbs.wait(mode="tee") == 0
        assert drove == [["vault"]]

    def test_waits_out_inflight_ingestion_then_settles(self, monkeypatch):
        import types
        entry = types.SimpleNamespace(kind="ingestion-full")
        # in flight once (a running full job), then cleared.
        states = [[(entry, None, 1)], []]
        monkeypatch.setattr(verbs, "_inflight_jobs",
                            lambda: states.pop(0) if states else [])
        monkeypatch.setattr(verbs, "_ready_sets", lambda: [])
        slept = []
        monkeypatch.setattr(verbs.time, "sleep", lambda s: slept.append(s))
        assert verbs.wait() == 0
        assert slept  # polled while the ingestion was in flight

    def test_consolidation_failure_surfaces(self, monkeypatch):
        monkeypatch.setattr(verbs, "_inflight_jobs", lambda: [])
        monkeypatch.setattr(verbs, "_ready_sets", lambda: ["vault"])
        monkeypatch.setattr(
            verbs, "_drive_consolidation",
            lambda sets, mode, subject=None, procs=None: 1)
        assert verbs.wait(mode="tee") == 1


class TestPauseStop:
    def test_pause_noop_when_idle(self, capsys):
        assert verbs.pause() == 0
        assert "no-op" in capsys.readouterr().out

    def test_stop_noop_when_idle(self, capsys):
        assert verbs.stop() == 0
        assert "no-op" in capsys.readouterr().out

    def test_pause_signals_and_stamps(self, tmp_path, monkeypatch, capsys):
        _register_job("job-a")
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-a", os.getpid())
        sent = []
        real_kill = os.kill

        def fake_kill(pid, sig):
            if sig in (signal.SIGTERM, signal.SIGKILL):
                sent.append(sig)
                return None
            return real_kill(pid, sig)  # liveness probes (sig 0) stay real

        monkeypatch.setattr(os, "kill", fake_kill)
        # Probe says alive until first SIGTERM lands, then dead.
        monkeypatch.setattr(
            verbs, "_pid_alive", lambda pid: not sent)
        assert verbs.pause() == 0
        assert signal.SIGTERM in sent
        assert (run_dir / "paused.flag").exists()
        entry = {e.job_id: e for e in job_ledger.load_jobs()}["job-a"]
        assert entry.state == JobState.PAUSED
        assert "paused job-a" in capsys.readouterr().out

    def test_stop_cancels_and_stamps(self, tmp_path, monkeypatch, capsys):
        _register_job("job-b")
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-b", os.getpid())
        sent = []
        monkeypatch.setattr(
            os, "kill",
            lambda pid, sig: sent.append(sig) if sig else None)
        monkeypatch.setattr(verbs, "_pid_alive", lambda pid: not sent)
        assert verbs.stop() == 0
        entry = {e.job_id: e for e in job_ledger.load_jobs()}["job-b"]
        assert entry.state == JobState.CANCELLED
        events = (run_dir / "llm-calls.jsonl").read_text(encoding="utf-8")
        assert "cycle_cancelled" in events
        assert "cancelled job-b" in capsys.readouterr().out

    def test_stale_running_row_not_signalled(self, tmp_path, monkeypatch,
                                             capsys):
        _register_job("job-c")
        _write_cycle_start(tmp_path / "jobs", "job-c", 999_999_999)
        monkeypatch.setattr(verbs, "_pid_alive", lambda pid: False)
        killed = []
        monkeypatch.setattr(os, "kill", lambda *a: killed.append(a))
        assert verbs.pause() == 0
        assert not killed
        assert "no-op" in capsys.readouterr().out


class TestPausePids:
    """The REPL-exit path: ledger-independent by design — the fast
    driver registers its ledger row only mid-startup, so a live child
    may have no row yet."""

    def test_pre_ledger_child_terminated_and_stamped(self, tmp_path,
                                                     monkeypatch, capsys):
        # Live child, run dir with cycle_start + config.json, NO ledger
        # row yet (killed inside the driver's startup window).
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-pre", 777)
        (run_dir / "config.json").write_text(json.dumps({
            "job_type": "ingestion-fast", "mode": "tee",
            "inputs": ["/tmp/a.md"]}), encoding="utf-8")
        terminated = []
        monkeypatch.setattr(
            verbs, "_terminate", lambda pid: terminated.append(pid))
        assert verbs.pause_pids({777}) == 0
        assert terminated == [777]
        assert (run_dir / "paused.flag").exists()
        # The minted row makes the run first-class paused: status lists
        # it and resume dispatches it.
        entry = {e.job_id: e for e in job_ledger.load_jobs()}["job-pre"]
        assert entry.state == JobState.PAUSED
        assert entry.kind == "ingestion-fast"
        assert "paused job-pre" in capsys.readouterr().out

    def test_pre_ledger_pause_is_resumable(self, tmp_path, monkeypatch):
        src = tmp_path / "a.md"
        src.write_text("x", encoding="utf-8")
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-rsm", 781)
        (run_dir / "config.json").write_text(json.dumps({
            "job_type": "ingestion-fast", "mode": "tee",
            "inputs": [str(src)]}), encoding="utf-8")
        monkeypatch.setattr(verbs, "_terminate", lambda pid: None)
        assert verbs.pause_pids({781}) == 0
        calls = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
                (calls.append((argv, extra_env)), (0, None))[1])
        assert verbs.resume() == 0
        (argv, extra_env), = calls
        assert argv[argv.index("--job") + 1] == "ingestion-fast"
        assert extra_env == {"BASEVAULT_RUN_NAME": "job-rsm"}
        assert not (run_dir / "paused.flag").exists()

    def test_pre_ledger_without_config_not_stamped(self, tmp_path,
                                                   monkeypatch, capsys):
        # No config.json → nothing resumable; the child just dies and
        # the dir is NOT advertised as paused.
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-ncf", 782)
        monkeypatch.setattr(verbs, "_terminate", lambda pid: None)
        assert verbs.pause_pids({782}) == 0
        assert not (run_dir / "paused.flag").exists()
        assert "job-ncf" not in {e.job_id for e in job_ledger.load_jobs()}
        assert "paused" not in capsys.readouterr().out

    def test_registered_child_also_flips_ledger(self, tmp_path,
                                                monkeypatch):
        _register_job("job-reg")
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-reg", 778)
        monkeypatch.setattr(verbs, "_terminate", lambda pid: None)
        assert verbs.pause_pids({778}) == 0
        assert (run_dir / "paused.flag").exists()
        entry = {e.job_id: e for e in job_ledger.load_jobs()}["job-reg"]
        assert entry.state == JobState.PAUSED

    def test_done_run_not_stamped(self, tmp_path, monkeypatch):
        run_dir = _write_cycle_start(tmp_path / "jobs", "job-done", 779)
        (run_dir / "run.log").write_text(
            "── DONE: all stages complete\n", encoding="utf-8")
        monkeypatch.setattr(verbs, "_terminate", lambda pid: None)
        assert verbs.pause_pids({779}) == 0
        assert not (run_dir / "paused.flag").exists()

    def test_child_without_run_dir_just_dies(self, monkeypatch, capsys):
        terminated = []
        monkeypatch.setattr(
            verbs, "_terminate", lambda pid: terminated.append(pid))
        assert verbs.pause_pids({780}) == 0
        assert terminated == [780]
        assert "paused" not in capsys.readouterr().out


class TestStatus:
    def test_lists_vault_file_states_and_jobs(self, tmp_path, capsys):
        from engine import vault
        src = tmp_path / "note.md"
        src.write_text("hello", encoding="utf-8")
        fdir = vault.file_state_dir(str(src))
        (fdir / "stages" / "00-ingestion").mkdir(parents=True)
        (fdir / "stages" / "03-extraction").mkdir(parents=True)
        _register_job("job-d", files=(str(src),))
        job_ledger.set_job_state("job-d", JobState.COMPLETED)
        assert verbs.status() == 0
        out = capsys.readouterr().out
        assert str(src) in out
        assert "2 stage(s)" in out
        assert "job-d" in out
        assert "completed" in out
        assert "run.log" in out


class TestInterruptedLoad:
    def test_exit_zero_without_done_is_not_success(self, tmp_path,
                                                   monkeypatch, capsys):
        src = tmp_path / "note.md"
        src.write_text("hello", encoding="utf-8")
        calls = []

        def fake_stream(argv, extra_env=None, procs=None):
            calls.append(argv)
            return 0, None  # SIGTERM'd runner: clean exit, no done event

        monkeypatch.setattr(verbs, "_stream_runner", fake_stream)
        assert verbs.load([str(src)]) == 3
        assert len(calls) == 1  # chain stops at the interrupted link
        assert "interrupted" in capsys.readouterr().out


class TestResume:
    def test_noop_when_nothing_paused(self, capsys):
        assert verbs.resume() == 0
        assert "no-op" in capsys.readouterr().out

    def _paused_job(self, tmp_path, job_id, kind, cfg):
        _register_job(job_id, kind=kind)
        job_ledger.set_job_state(job_id, JobState.PAUSED)
        run_dir = _write_cycle_start(tmp_path / "jobs", job_id, 1, kind=kind)
        (run_dir / "paused.flag").write_text("", encoding="utf-8")
        (run_dir / "config.json").write_text(json.dumps(cfg),
                                             encoding="utf-8")
        return run_dir

    def test_full_marker_resumes_under_its_job_type(self, tmp_path,
                                                    monkeypatch):
        run_dir = self._paused_job(
            tmp_path, "job-e", "ingestion-full",
            {"mode": "local", "job_type": "ingestion-full",
             "inputs": ["/tmp/a.md"]})
        calls = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
                (calls.append((argv, extra_env)), (0, None))[1])
        assert verbs.resume() == 0
        (argv, extra_env), = calls
        assert argv[argv.index("--job") + 1] == "ingestion-full"
        assert argv[argv.index("--resume-run-id") + 1] == "job-e"
        assert argv[argv.index("--mode") + 1] == "local"
        assert extra_env == {}
        assert not (run_dir / "paused.flag").exists()

    def test_fast_reruns_in_place_then_chains_full(self, tmp_path,
                                                   monkeypatch):
        src = tmp_path / "a.md"
        src.write_text("x", encoding="utf-8")
        self._paused_job(
            tmp_path, "job-f", "ingestion-fast",
            {"mode": "tee", "job_type": "ingestion-fast",
             "inputs": [str(src)]})
        calls = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
                (calls.append((argv, extra_env)),
                 (0, {"stage": "done"}))[1])
        assert verbs.resume() == 0
        (fast_argv, fast_env), (full_argv, full_env) = calls
        assert fast_argv[fast_argv.index("--job") + 1] == "ingestion-fast"
        assert "--resume-run-id" not in fast_argv
        assert fast_env == {"BASEVAULT_RUN_NAME": "job-f"}
        assert full_argv[full_argv.index("--job") + 1] == "ingestion-full"

    def test_consolidation_without_set_skipped(self, tmp_path,
                                               monkeypatch, capsys):
        self._paused_job(
            tmp_path, "job-g", "consolidation",
            {"mode": "tee", "job_type": "consolidation"})
        calls = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
                (calls.append(argv), (0, None))[1])
        assert verbs.resume() == 0
        assert not calls
        assert "no longer exists" in capsys.readouterr().out


class TestConsolidationTrigger:
    def _loadable(self, tmp_path):
        src = tmp_path / "note.md"
        src.write_text("hello", encoding="utf-8")
        return src

    def test_ready_set_consolidates_after_chain(self, tmp_path,
                                                monkeypatch):
        src = self._loadable(tmp_path)
        calls = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
                (calls.append(argv), (0, {"stage": "done"}))[1])
        monkeypatch.setattr(verbs, "_ready_sets", lambda: ["vault"])
        assert verbs.load([str(src)], mode="tee") == 0
        jobs = [argv[argv.index("--job") + 1] for argv in calls]
        assert jobs == ["ingestion-fast", "ingestion-full", "consolidation"]
        assert calls[-1][calls[-1].index("--set") + 1] == "vault"

    def test_no_ready_sets_means_no_extra_job(self, tmp_path,
                                              monkeypatch):
        src = self._loadable(tmp_path)
        calls = []
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
                (calls.append(argv), (0, {"stage": "done"}))[1])
        assert verbs.load([str(src)], mode="tee") == 0
        assert len(calls) == 2  # fast + full only

    def test_consolidation_failure_surfaces(self, tmp_path, monkeypatch):
        src = self._loadable(tmp_path)

        def fake_stream(argv, extra_env=None, procs=None):
            if "consolidation" in argv:
                return 1, {"stage": "error", "message": "boom"}
            return 0, {"stage": "done"}

        monkeypatch.setattr(verbs, "_stream_runner", fake_stream)
        monkeypatch.setattr(verbs, "_ready_sets", lambda: ["vault"])
        assert verbs.load([str(src)], mode="tee") == 1


class TestDeleteConsolidation:
    def _cfg(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))

    def test_delete_surfaces_consolidation_failure(self, tmp_path, monkeypatch):
        self._cfg(tmp_path, monkeypatch)
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
            (0, {"stage": "done", "deleted": ["f.md"]}))
        monkeypatch.setattr(verbs, "_consolidate_ready", lambda *a, **k: 7)
        assert verbs.delete("/x/f.md") == 7      # post-delete failure propagates

    def test_delete_ok_when_consolidation_ok(self, tmp_path, monkeypatch):
        self._cfg(tmp_path, monkeypatch)
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None:
            (0, {"stage": "done", "deleted": ["f.md"]}))
        monkeypatch.setattr(verbs, "_consolidate_ready", lambda *a, **k: 0)
        assert verbs.delete("/x/f.md") == 0

    def test_delete_failure_skips_consolidation(self, tmp_path, monkeypatch):
        self._cfg(tmp_path, monkeypatch)
        monkeypatch.setattr(
            verbs, "_stream_runner",
            lambda argv, extra_env=None, procs=None: (2, None))
        called = []
        monkeypatch.setattr(verbs, "_consolidate_ready",
                            lambda *a, **k: called.append(1) or 0)
        assert verbs.delete("/x/f.md") == 2      # delete failed → return its code
        assert not called                         # consolidation not attempted
