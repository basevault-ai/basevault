"""The CLI chat client mints one first-class conversation per session:
an app ``<iso-z>-<short-id>`` perma-id dir with a ``cli-chat-<N>`` alias
seeded into transcript.json, and scopes the sidecar's telemetry to it.
See cli.chat._mint_convo_dir."""
from __future__ import annotations

import json
import re

from cli.chat import ChatClient, _mint_convo_dir

_PERMA_ID = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z-[0-9A-Za-z]{4}$")


def _alias(convo) -> str:
    return json.loads((convo / "transcript.json").read_text())["alias"]


def test_dir_is_app_perma_id_not_the_alias(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    convo = _mint_convo_dir()
    # The dir is the perma-id (app-listable), NOT "cli-chat-1".
    assert _PERMA_ID.fullmatch(convo.name), convo.name
    assert convo.parent == tmp_path / ".basevault" / "chats"
    assert convo.is_dir()


def test_same_second_mints_get_unique_iso_prefix(tmp_path, monkeypatch):
    # The app keys a conversation on its 20-char ISO-Z prefix, so two
    # chats minted in the SAME wall-clock second must not share it —
    # the second advances to the next free second (mirrors the shell's
    # create_convo). Freeze the clock so both mints see the same second.
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(tmp_path / "chats"))
    monkeypatch.setattr("cli.chat.time.time", lambda: 1_784_000_000.0)
    a, b = _mint_convo_dir(), _mint_convo_dir()
    assert a.name != b.name
    assert a.name[:20] != b.name[:20], (a.name, b.name)
    assert _PERMA_ID.fullmatch(a.name) and _PERMA_ID.fullmatch(b.name)


def test_transcript_seeds_alias_and_identity(tmp_path, monkeypatch):
    root = tmp_path / "chats"
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(root))
    convo = _mint_convo_dir()
    t = json.loads((convo / "transcript.json").read_text())
    assert t["alias"] == "cli-chat-1"
    # Identity mirrors the shell's write_convo_transcript.
    assert t["cid"] == t["created"] == convo.name[:20]
    assert t["short_id"] == convo.name[21:] == t["label"]
    assert t["open"] is True and t["turns"] == []


def test_alias_honors_session_chats_root(tmp_path, monkeypatch):
    # A bound session points BASEVAULT_CHATS_ROOT at <session>/chats;
    # the convo (perma-id dir + cli-chat-1 alias) lands there.
    root = tmp_path / "session" / "chats"
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(root))
    convo = _mint_convo_dir()
    assert convo.parent == root
    assert _alias(convo) == "cli-chat-1"


def test_alias_increments_past_highest(tmp_path, monkeypatch):
    root = tmp_path / "chats"
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(root))
    assert _alias(_mint_convo_dir()) == "cli-chat-1"
    assert _alias(_mint_convo_dir()) == "cli-chat-2"
    assert _alias(_mint_convo_dir()) == "cli-chat-3"


def test_alias_scan_ignores_app_and_foreign_convos(tmp_path, monkeypatch):
    root = tmp_path / "chats"
    root.mkdir(parents=True)
    # An app convo (empty alias) and a renamed one must not perturb the
    # CLI's cli-chat-<N> numbering.
    (root / "2026-05-28T06-49-58Z-f7xv").mkdir()
    (root / "2026-05-28T06-49-58Z-f7xv" / "transcript.json").write_text(
        json.dumps({"alias": "", "short_id": "f7xv"}))
    (root / "2026-05-29T01-13-36Z-grdh").mkdir()
    (root / "2026-05-29T01-13-36Z-grdh" / "transcript.json").write_text(
        json.dumps({"alias": "Tax notes", "short_id": "grdh"}))
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(root))
    assert _alias(_mint_convo_dir()) == "cli-chat-1"


def test_client_mints_once_and_scopes_host_via_rebind_frame(
        tmp_path, monkeypatch):
    root = tmp_path / "chats"
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(root))
    client = ChatClient()
    # One conversation for the client's whole life — the REPL reuses a
    # single client across every turn, so the dir is stable.
    assert _PERMA_ID.fullmatch(client._convo_dir.name)
    assert _alias(client._convo_dir) == "cli-chat-1"

    captured: dict = {}
    written: list[str] = []

    class _FakeStdin:
        def write(self, s):
            written.append(s)

        def flush(self):
            pass

    class _FakeProc:
        stdin = _FakeStdin()

        def poll(self):
            return None

    def _fake_popen(argv, **kwargs):
        captured.update(kwargs)
        return _FakeProc()

    monkeypatch.setattr("cli.chat.subprocess.Popen", _fake_popen)
    client._ensure_proc()
    # The conversation scope travels as the FIRST frame — the same
    # in-process ``rebind`` the app shell uses (#1177) — not as env.
    assert "BASEVAULT_CHATBOT_CONVO_DIR" not in captured["env"]
    assert captured["env"]["BASEVAULT_CHATBOT_CLI"] == "1"
    frames = [json.loads(s) for s in written]
    assert frames == [
        {"kind": "rebind", "convo_dir": str(client._convo_dir)}]


# Every key the app persists on a done turn (ChatbotHelper's turn record),
# so an app-opened CLI convo renders identically to an app-produced one.
_APP_TURN_KEYS = {
    "id", "q", "a", "ts", "status", "durationMs", "runId", "resources",
    "refused", "retrieving", "retrievingQuery", "lookupLog",
    "lookupLogExpanded", "thinking",
}


def test_record_turn_persists_app_shaped_transcript(tmp_path, monkeypatch):
    root = tmp_path / "chats"
    monkeypatch.setenv("BASEVAULT_CHATS_ROOT", str(root))
    client = ChatClient()
    client.bound_run = "2026-01-01T00-00-00Z-abcd"
    client._turn_id = 1
    client._record_turn("hello?", "hi there", 1_000, {"resources": None})
    client._turn_id = 2
    client._record_turn("and again?", "yes", 2_000,
                        {"run": "2026-02-02T00-00-00Z-wxyz", "refused": True})

    t = json.loads((client._convo_dir / "transcript.json").read_text())
    # Identity survives the rewrites; turns carry the full app key set.
    assert t["alias"] == "cli-chat-1"
    assert t["short_id"] == client._convo_dir.name[21:]
    assert [(x["id"], x["q"], x["a"], x["status"]) for x in t["turns"]] == [
        (1, "hello?", "hi there", "done"),
        (2, "and again?", "yes", "done"),
    ]
    assert set(t["turns"][0].keys()) == _APP_TURN_KEYS
    assert t["turns"][0]["ts"] == 1_000
    # runId falls back to the bound run; the done event's `run` wins when set.
    assert t["turns"][0]["runId"] == "2026-01-01T00-00-00Z-abcd"
    assert t["turns"][1]["runId"] == "2026-02-02T00-00-00Z-wxyz"
    assert t["turns"][1]["refused"] is True
