"""
Tests for config-backed sets membership: auto-assign semantics
(vault always, golden never), curation survival, deletion cascade's
membership half, and non-destructive config.json merging (the store
is shared with app preferences — other keys must ride through
byte-identical).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from engine import vault as S


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(tmp_path / "config.json"))


def test_auto_assign_vault_only_golden_stays_empty():
    assert S.auto_assign_on_ingest(["/in/a.md"]) == ["/in/a.md"]
    assert S.auto_assign_on_ingest(["/in/b.md"]) == ["/in/b.md"]
    assert S.auto_assign_on_ingest(["/in/c.md"]) == ["/in/c.md"]
    assert S.auto_assign_on_ingest(["/in/c.md"]) == []  # known path
    assert S.files_in_set(S.VAULT) == ["/in/a.md", "/in/b.md", "/in/c.md"]
    # Golden is curation-only — no default membership, ever.
    assert S.files_in_set(S.GOLDEN) == []


def test_group_ingest_lands_in_vault_only():
    batch = ["/in/a.md", "/in/b.md", "/in/c.md", "/in/d.md"]
    assert S.auto_assign_on_ingest(batch) == batch
    assert S.files_in_set(S.VAULT) == batch
    assert S.files_in_set(S.GOLDEN) == []


def test_reingest_never_undoes_curation():
    S.auto_assign_on_ingest(["/in/a.md", "/in/b.md"])
    S.add_to_set(["/in/a.md"], S.GOLDEN)  # explicit curation
    S.remove_from_set(["/in/a.md"], S.GOLDEN)
    # Re-ingest of known paths: no membership change at all.
    assert S.auto_assign_on_ingest(["/in/a.md", "/in/b.md"]) == []
    assert S.sets_for_file("/in/a.md") == ["vault"]


def test_membership_is_many_to_many_and_dedup():
    S.add_to_set(["/in/a.md"], "work")
    S.add_to_set(["/in/a.md", "/in/b.md"], "work")
    assert S.files_in_set("work") == ["/in/a.md", "/in/b.md"]
    S.add_to_set(["/in/a.md"], S.GOLDEN)
    assert sorted(S.sets_for_file("/in/a.md")) == ["golden", "work"]
    with pytest.raises(ValueError):
        S.add_to_set(["/in/a.md"], "")


def test_remove_everywhere_reports_sets():
    S.auto_assign_on_ingest(["/in/a.md"])
    S.add_to_set(["/in/a.md"], "work")
    removed = S.remove_everywhere("/in/a.md")
    assert sorted(removed) == ["vault", "work"]
    assert S.sets_for_file("/in/a.md") == []
    assert S.remove_everywhere("/in/ghost.md") == []


def test_other_config_keys_ride_through_untouched(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(cfg))
    cfg.write_text(json.dumps({
        "mode": "tee", "subject": "X",
        "vault_files": ["/in/a.md"], "stage_models": {"extract": "m"},
    }), encoding="utf-8")
    S.auto_assign_on_ingest(["/in/a.md"])
    after = json.loads(cfg.read_text())
    assert after["mode"] == "tee" and after["subject"] == "X"
    assert after["vault_files"] == ["/in/a.md"]
    assert after["stage_models"] == {"extract": "m"}
    assert after["sets"] == {"vault": ["/in/a.md"]}


def test_corrupt_or_missing_config_degrades():
    assert S.all_sets() == {}
    p = Path(os.environ["BASEVAULT_APP_CONFIG"])
    p.write_text("{not json", encoding="utf-8")
    assert S.all_sets() == {}
    S.add_to_set(["/in/a.md"], S.VAULT)  # recovers on next write
    assert S.files_in_set(S.VAULT) == ["/in/a.md"]


_ASSIGN_SNIPPET = """
import sys
sys.path.insert(0, {src!r})
from engine import vault as sets
sets.auto_assign_on_ingest(["/in/p.md"])
"""


def test_membership_persists_across_processes(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(cfg))
    src = str(Path(__file__).resolve().parents[2])
    subprocess.run(
        [sys.executable, "-c", _ASSIGN_SNIPPET.format(src=src)],
        check=True, timeout=60,
        env={**os.environ, "BASEVAULT_APP_CONFIG": str(cfg)},
    )
    assert S.files_in_set(S.VAULT) == ["/in/p.md"]
    assert S.files_in_set(S.GOLDEN) == []


def test_sets_stay_consistent_with_the_file_list(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(cfg))
    cfg.write_text(json.dumps({"vault_files": ["/in/a.md", "/in/b.md"]}),
                   encoding="utf-8")
    S.auto_assign_on_ingest(["/in/a.md", "/in/b.md"])
    # A member not in the file list never lands (write-time filter)...
    S.add_to_set(["/in/ghost.md"], "work")
    assert S.files_in_set("work") == []
    # ...and a member ORPHANED by a file-list removal is reported +
    # dropped by reconcile.
    data = json.loads(cfg.read_text())
    data["vault_files"] = ["/in/a.md"]
    cfg.write_text(json.dumps(data), encoding="utf-8")
    assert S.reconcile_with_inputs() == ["/in/b.md"]
    assert S.files_in_set(S.VAULT) == ["/in/a.md"]
    assert S.reconcile_with_inputs() == []  # idempotent


def test_an_old_releases_inputs_list_never_filters_the_sets(tmp_path, monkeypatch):
    """A release before the single vault kept its file list under "inputs".
    The single-vault app neither reads nor rewrites it: it does not narrow
    set membership, and it survives every set write untouched."""
    cfg = tmp_path / "config.json"
    monkeypatch.setenv("BASEVAULT_APP_CONFIG", str(cfg))
    cfg.write_text(json.dumps({"inputs": ["/old/x.md"],
                               "vault_files": ["/in/a.md"]}), encoding="utf-8")
    S.auto_assign_on_ingest(["/in/a.md"])
    assert S.files_in_set(S.VAULT) == ["/in/a.md"]
    assert S.reconcile_with_inputs() == []
    assert json.loads(cfg.read_text())["inputs"] == ["/old/x.md"]


def test_drop_set_state_removes_setvault_and_empty_config(tmp_path, monkeypatch):
    """Derived state follows the source: when a set falls below the
    consolidation gate, drop_set_state removes its set-vault dir (set-wide
    synthesis + db); at 0 members it also drops the config entry."""
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    S.add_to_set(["/in/a.md", "/in/b.md"], "work")
    setdir = S.set_state_dir("work")                     # vault/set-work
    (setdir / "stages" / "05-patterns").mkdir(parents=True)
    (setdir / "vectors.db").write_text("db", encoding="utf-8")
    assert setdir.exists()

    # Drop to 1 member → set-vault dir goes, config entry stays (lone member).
    S.remove_from_set(["/in/a.md"], "work")
    assert S.drop_set_state("work") is True
    assert not setdir.exists()
    assert S.files_in_set("work") == ["/in/b.md"]

    # Drop to 0 members → dir (recreated to prove removal) + config entry go.
    S.remove_from_set(["/in/b.md"], "work")
    S.set_state_dir("work")
    assert S.drop_set_state("work") is True
    assert not (tmp_path / "vault" / "set-work").exists()
    assert "work" not in S.all_sets()

    assert S.drop_set_state("work") is False             # nothing left → no-op


def test_delete_cascade_drops_setvault_when_below_gate(tmp_path, monkeypatch):
    """The delete cascade drops the set-vault only when a set EMPTIES — a lone
    survivor stays (it re-consolidates via single-file consolidation)."""
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    from engine.jobs.consolidation_job_driver import GATE_MIN_FILES
    S.add_to_set(["/in/a.md", "/in/b.md"], S.VAULT)
    sd = S.set_state_dir(S.VAULT)
    (sd / "stages").mkdir(parents=True)

    def _cascade(path):
        left = S.remove_everywhere(path)
        return [sid for sid in left
                if len(S.files_in_set(sid)) < GATE_MIN_FILES
                and S.drop_set_state(sid)]

    # A lone survivor keeps its set-vault (still consolidatable).
    assert _cascade("/in/a.md") == []
    assert sd.exists()
    # Emptying the set drops it.
    assert _cascade("/in/b.md") == [S.VAULT]
    assert not sd.exists()


def test_drop_set_state_rejects_malformed_id_before_rmtree(tmp_path, monkeypatch):
    """Validate the set id BEFORE building a path for rmtree — a malformed id
    (slash/dot/traversal) must raise, never destroy an unintended dir."""
    monkeypatch.setenv("BASEVAULT_VAULT_DIR", str(tmp_path / "vault"))
    victim = tmp_path / "vault" / "keepme"
    victim.mkdir(parents=True)
    for bad in ("../keepme", "a/b", "..", "", "Bad-Caps"):
        with pytest.raises(ValueError):
            S.drop_set_state(bad)
    assert victim.exists()          # nothing destroyed
