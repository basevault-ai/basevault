"""Tests for the per-job record store (#1064) and the two job types that
write it — local-cache-warmup (prewarm) and attestation.

Pins the representation contract the unified jobs list reads: a job's run
lands one pretty-JSON record under ``jobs/<store_dir>/<id>.json`` with an
id/type/status/tasks shape, the store dir is decoupled from the job_type
(human's ``jobs/prewarm/`` vs type ``local-cache-warmup``), and the
attestation wrapper records WITHOUT touching the verify result.
"""
import json
import os

from engine import job_records
from engine.jobs.attestation_job import AttestationJob
from engine.jobs.local_cache_warmup_job import LocalCacheWarmupJob


def _jobs_root(monkeypatch, tmp_path):
    monkeypatch.setenv("BASEVAULT_JOBS_ROOT", str(tmp_path))
    return tmp_path


def test_start_writes_running_record_with_pending_tasks(monkeypatch, tmp_path):
    root = _jobs_root(monkeypatch, tmp_path)
    rec = job_records.start(
        "prewarm", "local-cache-warmup", "Local Cache Warmup",
        ["local_model_warmup", "local_cache_prefill"], mode="local",
    )
    assert rec.path == root / "prewarm" / f"{rec.id}.json"
    body = json.loads(rec.path.read_text())
    assert body["status"] == "running"
    assert body["job_type"] == "local-cache-warmup"
    assert body["mode"] == "local"
    assert [t["name"] for t in body["tasks"]] == ["local_model_warmup", "local_cache_prefill"]
    assert all(t["status"] == "pending" for t in body["tasks"])
    # id is the standard <iso-z>-<short_id> perma-id, colon-form created_at.
    assert body["id"].endswith(body["short_id"]) and len(body["short_id"]) == 4
    assert "T" in body["created_at"] and body["created_at"].endswith("Z")


def test_finish_flips_status_and_per_task_override(monkeypatch, tmp_path):
    _jobs_root(monkeypatch, tmp_path)
    rec = job_records.start(
        "prewarm", "local-cache-warmup", "Local Cache Warmup",
        ["local_model_warmup", "local_cache_prefill"],
    )
    rec.finish(True, task_status={"local_model_warmup": "completed"})
    body = json.loads(rec.path.read_text())
    assert body["status"] == "completed"
    by = {t["name"]: t["status"] for t in body["tasks"]}
    assert by == {"local_model_warmup": "completed", "local_cache_prefill": "completed"}


def test_write_completed_one_shot_failed_record(monkeypatch, tmp_path):
    _jobs_root(monkeypatch, tmp_path)
    rec = job_records.write_completed(
        "attestation", "attestation", "Attestation", ["attestation"],
        ok=False, mode="tee", error="router_down",
    )
    body = json.loads(rec.path.read_text())
    assert body["status"] == "failed"
    assert body["error"] == "router_down"
    assert body["tasks"] == [{"name": "attestation", "status": "failed"}]
    # #1185: no `debug` supplied → the key is omitted so records without
    # diagnostics keep their existing shape (no empty key on the wire).
    assert "debug" not in body


def test_write_completed_persists_debug_when_supplied(monkeypatch, tmp_path):
    # #1185: a job type's free-form diagnostics round-trip onto the record.
    _jobs_root(monkeypatch, tmp_path)
    diag = {"transient": True, "failure_class": "router_down", "constituents": []}
    rec = job_records.write_completed(
        "attestation", "attestation", "Attestation", ["attestation"],
        ok=False, mode="tee", error="router_down", debug=diag,
    )
    assert json.loads(rec.path.read_text())["debug"] == diag


def test_store_dir_decoupled_from_job_type(monkeypatch, tmp_path):
    # PIN (#1064): prewarm records live in jobs/prewarm/ even though the
    # job_type is "local-cache-warmup".
    root = _jobs_root(monkeypatch, tmp_path)
    job = LocalCacheWarmupJob()
    assert job.STORE_DIR == "prewarm" and job.JOB_TYPE == "local-cache-warmup"
    rec = job_records.start(job.STORE_DIR, job.JOB_TYPE, job.name().value,
                            [p.value for p in job.phase_names()])
    assert rec.path.parent == root / "prewarm"
    assert json.loads(rec.path.read_text())["job_type"] == "local-cache-warmup"


def test_job_classes_declare_expected_phases():
    w = LocalCacheWarmupJob()
    assert [p.value for p in w.phase_names()] == ["local_model_warmup", "local_cache_prefill"]
    a = AttestationJob()
    assert [p.value for p in a.phase_names()] == ["attestation"]


def test_attest_and_record_writes_record_and_preserves_result(monkeypatch, tmp_path):
    # The wrapper records a job entry but returns the verify result verbatim
    # (byte-identical dict) — the verify/fail-closed path is not perturbed.
    root = _jobs_root(monkeypatch, tmp_path)
    from engine import attestation_view

    # A realistic panel-shaped result: one constituent whose enclave carries
    # the multi-KB raw-quote blobs, plus the top-level `enclaves` alias.
    enclave = {"host": "h", "live_measurement": "abc", "match": True,
               "raw_quote_hex": "de" * 4000, "raw_quote_b64gz": "z" * 2000}
    result = {
        "ok": True, "error": None, "provider": "tinfoil", "model": "m",
        "transient": False, "failure_class": None,
        "router": dict(enclave),
        "enclaves": [enclave],
        "constituents": [{"model": "m", "ok": True, "enclaves": [enclave]}],
    }
    import copy as _copy
    original = _copy.deepcopy(result)
    monkeypatch.setattr(attestation_view, "attest_tinfoil_pipeline", lambda: result)
    out = attestation_view.attest_and_record()
    # The returned result is byte-for-byte unchanged (verify path not perturbed,
    # live UI still gets the raw quotes).
    assert out == original
    written = list((root / "attestation").glob("*.json"))
    assert len(written) == 1
    body = json.loads(written[0].read_text())
    assert body["job_type"] == "attestation" and body["status"] == "completed"
    # #1185: the panel-shaped result is persisted under `debug` so the detail
    # view renders the same AttestationPanel the button does — but the bulky
    # raw-quote blobs are stripped from EVERY enclave (router, top-level, and
    # per-constituent) so the jobs-list hot path stays small.
    dbg = body["debug"]
    assert dbg["ok"] is True and dbg["provider"] == "tinfoil"
    assert dbg["router"]["live_measurement"] == "abc"  # panel fields kept
    for enc in [dbg["router"], dbg["enclaves"][0], dbg["constituents"][0]["enclaves"][0]]:
        assert "raw_quote_hex" not in enc
        assert "raw_quote_b64gz" not in enc
    # The raw-quote strip is exhaustive: the serialized record contains none.
    assert "raw_quote_hex" not in written[0].read_text()


def test_attest_and_record_record_failure_never_breaks_verify(monkeypatch, tmp_path):
    # If recording blows up, the verify result must still return intact.
    from engine import attestation_view

    monkeypatch.setattr(attestation_view, "attest_tinfoil_pipeline",
                        lambda: {"ok": False, "error": "x"})
    monkeypatch.setattr(job_records, "write_completed",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    out = attestation_view.attest_and_record()
    assert out == {"ok": False, "error": "x"}


def test_start_and_write_completed_attach_task_details(monkeypatch, tmp_path):
    # #1064: non-LLM stages carry a human `detail` describing what they do.
    _jobs_root(monkeypatch, tmp_path)
    rec = job_records.start(
        "prewarm", "local-cache-warmup", "Local Cache Warmup",
        ["local_model_warmup", "local_cache_prefill"],
        task_details={"local_model_warmup": "load weights", "local_cache_prefill": "prefill preamble"},
    )
    by = {t["name"]: t.get("detail") for t in json.loads(rec.path.read_text())["tasks"]}
    assert by == {"local_model_warmup": "load weights", "local_cache_prefill": "prefill preamble"}

    rec2 = job_records.write_completed(
        "attestation", "attestation", "Attestation", ["attestation"],
        ok=True, mode="tee", task_details={"attestation": "verify enclave"},
    )
    t = json.loads(rec2.path.read_text())["tasks"][0]
    assert t["detail"] == "verify enclave" and t["status"] == "completed"


def test_task_detail_omitted_when_not_provided(monkeypatch, tmp_path):
    # Backward-compat: no task_details → no `detail` key (LLM tasks and old
    # records keep their {name,status} shape).
    _jobs_root(monkeypatch, tmp_path)
    rec = job_records.start("prewarm", "local-cache-warmup", "W", ["local_model_warmup"])
    assert json.loads(rec.path.read_text())["tasks"] == [
        {"name": "local_model_warmup", "status": "pending"}
    ]


def test_start_retain_bounds_store_count(monkeypatch, tmp_path):
    # A high-frequency store (prewarm) with retain=N keeps only N records —
    # prune-on-write — instead of growing unbounded.
    root = _jobs_root(monkeypatch, tmp_path)
    for _ in range(7):
        job_records.start(
            "prewarm", "local-cache-warmup", "W", ["local_model_warmup"],
            retain=3,
        )
    assert len(list((root / "prewarm").glob("*.json"))) == 3


def test_prune_keeps_newest_by_mtime_not_filename(monkeypatch, tmp_path):
    # A prewarm burst mints several records in the same second; the perma-id
    # is only second-precision with a random suffix, so pruning must key on
    # mtime (recency), not filename. Here the names sort OPPOSITE to their
    # mtimes, so a filename-sort prune would keep the wrong three.
    root = _jobs_root(monkeypatch, tmp_path)
    store = root / "prewarm"
    store.mkdir(parents=True)
    stamp = "2026-07-17T00-00-00Z"
    suffixes = ["aaaa", "bbbb", "cccc", "dddd", "eeee"]  # lexically ascending
    for i, sfx in enumerate(suffixes):
        p = store / f"{stamp}-{sfx}.json"
        p.write_text("{}")
        os.utime(p, (0, 1000 - i))  # invert: lexically-first name is newest
    job_records._prune_store("prewarm", 3)
    remaining = {p.stem for p in store.glob("*.json")}
    # Newest-3 by mtime are the lexically-smallest names — the opposite of
    # what a filename sort would have kept.
    assert remaining == {f"{stamp}-aaaa", f"{stamp}-bbbb", f"{stamp}-cccc"}


def test_start_without_retain_is_unbounded(monkeypatch, tmp_path):
    # Default (no cap): every record persists — attestation and other
    # low-frequency stores keep their full history.
    root = _jobs_root(monkeypatch, tmp_path)
    for _ in range(5):
        job_records.start("prewarm", "local-cache-warmup", "W", ["local_model_warmup"])
    assert len(list((root / "prewarm").glob("*.json"))) == 5


def test_local_cache_warmup_declares_record_retention():
    # The prewarm job caps its store; the value is the policy the sidecar
    # passes to job_records.start(retain=...).
    assert LocalCacheWarmupJob.RECORD_RETENTION == 3


def test_job_classes_declare_phase_details():
    w = LocalCacheWarmupJob()
    wd = w.phase_details()
    assert set(wd) == {"local_model_warmup", "local_cache_prefill"}
    assert all(isinstance(v, str) and v for v in wd.values())
    a = AttestationJob()
    ad = a.phase_details()
    assert set(ad) == {"attestation"} and "enclave" in ad["attestation"]
