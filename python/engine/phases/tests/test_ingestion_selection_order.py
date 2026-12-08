"""Several selected files are parsed in parallel; their documents come out
in selection order however the parses finish, so the same selection
builds the same prompts every run."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from engine.models import Mode
from engine.phases import ingestion
from engine.schema import Document, SourceType


def test_documents_follow_the_selection_when_the_second_file_parses_first(monkeypatch):
    second_done = threading.Event()

    def ingest(path, vision_mode=Mode.TEE):
        if path == "first.md":
            second_done.wait(timeout=5)
            time.sleep(0.2)  # let the second parse finish well before this one
        else:
            second_done.set()
        return [Document(id=path, source_path=path, source_type=SourceType.MD_FILE,
                         content=path, title=path, date="", file_id=path)]

    monkeypatch.setattr(ingestion, "ingest", ingest)
    ctx = SimpleNamespace(mode=Mode.TEE, progress_tracker=None, log_stage=lambda *a: None,
                          emit=lambda *a: None, log_write=lambda *a: None)

    docs = ingestion.acquire_documents(ctx, ["first.md", "second.md"], {})

    assert [d.id for d in docs] == ["first.md", "second.md"]
