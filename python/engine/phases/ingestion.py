"""Ingestion (vision) phase on the kernel (issue #912).

INGESTION is the per-image vision LLM step: each pending image Document is
transcribed by a vision model and its description becomes the doc's
content. One image per call; the work can't be reduced (you can't sample
half an image), so on a sizing failure the kernel's degrading ladder runs
same-input → reasoning-off → model-fallback → stop (`sample_llm_call`
returns None) — exactly the legacy vision ladder
(`describe_images_all` used `sizing_strategy="sample"` with
`sample_down → None`). `RetryPolicy` already special-cases
`PhaseName.INGESTION_VISION` (no SAMPLE; give up after model-fallback).

Multimodal: the phase builds the image as an OpenAI ``image_url``
content-part list (`LlmCall.messages` content is `str | list[dict]`).
Tinfoil sends it verbatim; `OllamaProvider` translates the ``image_url``
parts into its separate ``images`` field. The image encode
(`vision.encode_image`), the prompt (`vision._DEFAULT_VISION_PROMPT`) and
the preamble strip (`vision._strip_preamble`) are reused VERBATIM.
"""
from __future__ import annotations

from typing import override

from kernel.abstractions import Job, LlmCall, Phase, PhaseResult
from kernel.enums import LlmStatus, PhaseName
from kernel.execution_env import BoundExecutionEnv

import json
import re
import shutil
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from engine.budgets import max_workers
from engine.models import Mode, TEE_VISION_MODEL
from engine.phases.stage_run import fire_stage_done
from engine.schema import Document, SourceType


# ═══ Vision: the per-image LLM half of Stage 0 ═══════════════════════════════


# Vision ship default per mode. LOCAL is DELIBERATELY absent: there is
# no one local vision model id that's correct across both backends
# (`local_backend=mlx` wants `local_mlx_model`, `=ollama` wants
# `local_model`) — the user's actual local model already lives in
# config, and `get_mode_spec(LOCAL)` resolves it per backend. A
# hardcoded LOCAL entry would necessarily pick a tag belonging to one
# backend and break the other. Consumers that read
# `_VISION_MODEL.get(mode, spec.model_id)` (e.g. `runner.py`) fall
# through to the spec's `model_id` for LOCAL on their own; the
# inference path below resolves LOCAL via
# `get_mode_spec(Mode.LOCAL).model_id` directly.
_VISION_MODEL = {
    Mode.TEE: TEE_VISION_MODEL,
}


# Per-call output ceilings. A transcript itself fits well under 4096 (the
# reasoning-off default). With reasoning ON the model spends thousands of
# tokens thinking
# BEFORE the transcript (kimi-k2-6 observed ~5.5k reasoning tokens on a
# single screenshot); a 4096 TOTAL cap truncates mid-thought and returns
# empty visible output, so reasoning-on calls get a far larger ceiling that
# comfortably covers thinking + transcript (still a small fraction of the
# model's window — generation stops once the transcript is done).
_VISION_MAX_OUTPUT = 4096
_VISION_MAX_OUTPUT_REASONING = 32768


_DEFAULT_VISION_PROMPT = """\
Describe the visual content of this image AND transcribe any visible text \
verbatim, preserving the text's layout and structure. Include both when \
both are present. Output only the description when there is no visible \
text. Output only the transcription when the image is purely text (a \
screenshot, document, or chat capture with no separable visual subject) — \
do not fabricate a visual description in that case.

Output ONLY the description and/or transcription itself. Do NOT include \
any preamble such as 'Got it', 'Here is', 'Let me', 'Sure', 'The image \
shows', or any meta-commentary. Start directly with the content.

For screenshots, enumerate the people in the conversation (if visible) at \
the top of the transcript. Each line in the output must have the name of \
a sender and a timestamp.

Be aware of who is the person taking the screenshot (the Author) and who \
is the other person (the Other). In most messaging applications, messages \
from the Author are right-aligned within blue, green, or colored bubbles; \
messages from the Other are left-aligned with grey bubbles.

Explicitly point out quotes — bubbles which respond to previous messages. \
In most cases the Other quotes an older message from the Author, or vice \
versa. If a name for the other person is visible in the screenshot, use \
that name on each line where a message comes from them.

Expected format for screenshots:
Screenshot of a conversation with Alex
[Tue, Jan 30 2020 4:46pm][gray bubble][Alex] Hi!
[Tue, Jan 30 2020 4:47pm][gray bubble][Alex] You still coming?
[Tue, Jan 30 2020 5:15pm][green bubble][Author] Almost! See you soon\
"""


_PREAMBLE_PATTERNS = [
    re.compile(r"^(got it|sure|here(?: is| you go)|let me|okay|ok)[,.!]?\s*.*?[.\n]", re.IGNORECASE),
    re.compile(r"^(the image shows|this image (?:shows|contains|depicts))\s*.*?[.\n]", re.IGNORECASE),
    re.compile(r"^i('ll| will| can)?\s*(transcribe|describe|analyze).*?[.\n]", re.IGNORECASE),
]


def _heic_to_jpeg_bytes(p: Path) -> bytes:
    """Decode a HEIC/HEIF image to JPEG bytes via the macOS built-in
    ``sips`` tool. BaseVault ships as a macOS app, so ``sips`` is always
    present. This keeps HEIC (Apple's default photo format) ingestion
    working without bundling a GPL/LGPL-licensed HEVC codec — pillow-heif's
    wheel embeds GPLv2 ``x265`` even though we only ever decode, which would
    pull GPL into the otherwise-permissive ship."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.jpg"
        subprocess.run(
            ["sips", "-s", "format", "jpeg", str(p), "--out", str(out)],
            check=True, capture_output=True,
        )
        return out.read_bytes()


def encode_image(image_path: str) -> tuple[str, str]:
    """Read an image and return ``(base64, media_type)``. JPG/PNG/WebP/GIF
    pass through; HEIC/HEIF go through macOS ``sips``; everything else
    (BMP/TIFF, …) is converted to JPEG via PIL. Used by the kernel
    INGESTION phase."""
    import base64

    p = Path(image_path)
    suffix = p.suffix.lower()
    native = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif",
    }
    if suffix in native:
        return base64.b64encode(p.read_bytes()).decode("ascii"), native[suffix]
    if suffix in (".heic", ".heif"):
        try:
            return base64.b64encode(_heic_to_jpeg_bytes(p)).decode("ascii"), "image/jpeg"
        except Exception as e:
            raise RuntimeError(f"Cannot read image {p}: {e}") from e
    try:
        import io

        from PIL import Image
        img = Image.open(str(p))
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"
    except Exception as e:
        raise RuntimeError(f"Cannot read image {p}: {e}") from e


def _strip_preamble(text: str) -> str:
    """Best-effort removal of common model preambles from vision output."""
    t = text.lstrip()
    for _ in range(3):  # strip up to 3 layers of preamble
        before = t
        for pat in _PREAMBLE_PATTERNS:
            t = pat.sub("", t, count=1).lstrip()
        if t == before:
            break
    return t.strip()



class IngestionPhase(Phase):
    def __init__(self, job: Job):
        super().__init__(job)
        self._docs: list = []
        self._prompt: str = _DEFAULT_VISION_PROMPT

    @override
    def name(self) -> PhaseName:
        return PhaseName.INGESTION_VISION

    @override
    def init_from_memory(self, input: PhaseResult) -> bool:
        self._state = dict(input.data)
        # Control hook, not phase data: pop so the callable never
        # propagates into the output PhaseResult splat.
        on_planned = self._state.pop("on_vision_planned", None)
        images = input.data.get("images")
        if images is None:
            # Pipeline path: pick the pending-vision image docs out of the
            # full all_docs set (the runner flags them `_pending_vision`).
            from engine.schema import SourceType

            images = [
                d for d in input.data.get("all_docs", [])
                if d.source_type == SourceType.IMAGE
                and d.metadata.get("_pending_vision")
            ]
        self._docs = list(images)
        self._prompt = input.data.get("prompt", _DEFAULT_VISION_PROMPT)
        if on_planned is not None and self._docs:
            on_planned(len(self._docs))
        return True

    @override
    def init_from_disk(self) -> None:
        raise NotImplementedError("IngestionPhase always inits from memory")

    @override
    def validate(self, payload) -> LlmStatus | None:
        # Any non-empty transcript is OK; the empty case is caught upstream
        # (compute_status → LOAD) and settles as a failed image after the
        # degrading ladder exhausts.
        if not isinstance(payload, str) or not payload.strip():
            return LlmStatus.SUCCESS_EMPTY
        return None

    @override
    def halve_llm_call(self, call: LlmCall) -> list[LlmCall]:
        return []  # can't halve a single image

    @override
    def sample_llm_call(self, call: LlmCall) -> LlmCall | None:
        return None  # can't reduce a single image — stop (vision's ladder)

    @override
    def checkpoint(self) -> None:
        pass

    def _build_call(self, doc) -> LlmCall:
        b64, media_type = encode_image(doc.source_path)
        content = [
            {"type": "text", "text": self._prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:{media_type};base64,{b64}"}},
        ]
        return self.new_call(
            [{"role": "user", "content": content}],
            _VISION_MAX_OUTPUT,
            None,
            context=doc,
        )

    @override
    def run_main(self, execution_env: BoundExecutionEnv | None) -> PhaseResult:
        assert execution_env is not None
        if not self._docs:
            return PhaseResult({**self._state, "images": []})

        # One independent call-chain per image, fanned via run_all.
        calls = [self._build_call(doc) for doc in self._docs]
        results = execution_env.run_all(calls)

        for doc, responses in zip(self._docs, results):
            text = ""
            for response in responses:
                if isinstance(response.payload, str) and response.payload.strip():
                    text = response.payload
            stripped = _strip_preamble(text)
            if stripped:
                doc.content = stripped
                doc.metadata.pop("_pending_vision", None)
            else:
                doc.metadata["_vision_failed"] = True
                doc.metadata["_vision_skip_reason"] = "empty-output"
        # Phase logic lives IN the phase: drop vision-failed docs from
        # the accumulated doc set (extract has nothing useful to do with
        # an empty image document) — segment path and flat one-Job.run
        # path alike. The failed docs stay visible on "vision_failed"
        # for the root's narration.
        failed = [d for d in self._docs if d.metadata.get("_vision_failed")]
        out_state = {**self._state, "images": self._docs, "vision_failed": failed}
        if failed and isinstance(self._state.get("all_docs"), list):
            out_state["all_docs"] = [
                d for d in self._state["all_docs"]
                if not d.metadata.get("_vision_failed")
            ]
        out_state = self._finish_ingestion(out_state)
        fire_stage_done(self._state, PhaseName.INGESTION_VISION, out_state)
        return PhaseResult(out_state)

    def _finish_ingestion(self, out_state: dict) -> dict:
        """Complete the ingestion stage's own output when the pipeline
        root asks for it ("preprocess_dir" in state): snapshot the
        canonical per-file text to disk and reconcile the files manifest
        — the append-only, file_id-keyed registry whose POSITIONS drive
        cache-stable entity-batch packing. Hashing the post-preprocess
        (vision-transcribed, normalized) content keeps reformat-only
        edits from invalidating. Exports "preprocessed_files" +
        "manifest_pos" for downstream phases and the root's marker."""
        stage_dir = out_state.get("preprocess_dir")
        if not stage_dir:
            return out_state
        import hashlib as _hashlib
        from engine.files_manifest import (
            position_index as _manifest_position_index,
            update_manifest as _update_manifest,
        )

        docs = out_state.get("all_docs", [])
        preprocessed_files = preprocess(docs, Path(stage_dir))
        discovered = []
        for pf in sorted(preprocessed_files, key=lambda p: p.file_id):
            try:
                content_bytes = pf.path.read_bytes()
            except OSError:
                continue
            discovered.append(
                (pf.file_id, _hashlib.sha256(content_bytes).hexdigest())
            )
        entries = _update_manifest(discovered)
        return {
            **out_state,
            "preprocessed_files": preprocessed_files,
            "manifest_reconciled": len(discovered),
            "manifest_entries_total": len(entries),
            "manifest_pos": _manifest_position_index(entries),
        }


# ═══ Preprocessor: bundle segmentation ═══════════════════════════════════════


@dataclass
class PreprocessedFile:
    """One preprocessed markdown file on disk."""
    file_id: str
    path: Path
    size: int


def preprocess(docs: list[Document], stage_dir: Path) -> list[PreprocessedFile]:
    """
    Write each unique file_id's preprocessed content to a markdown file
    under `stage_dir/documents/` (where stage_dir is the ingestion stage
    dir, typically `run_dir/stages/00-ingestion`).

    Multiple Documents can share a file_id (e.g. Day One JSON with many
    entries, each becoming its own Document with the same file_id plus a
    uuid suffix on id). For preprocessing we group by file_id and write
    one markdown file per source file.

    Returns a list of PreprocessedFile records for the vault exporter.
    """
    out_root = stage_dir / "documents"
    out_root.mkdir(parents=True, exist_ok=True)

    # Group documents by their file_id (the stable short identifier).
    by_file: dict[str, list[Document]] = {}
    for d in docs:
        fid = d.file_id or d.id
        by_file.setdefault(fid, []).append(d)

    results: list[PreprocessedFile] = []
    for file_id, group in by_file.items():
        content = _merge_documents(group)
        out_path = out_root / f"{file_id}.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        results.append(PreprocessedFile(
            file_id=file_id,
            path=out_path,
            size=len(content.encode("utf-8")),
        ))

    return results


def _merge_documents(group: list[Document]) -> str:
    """
    Produce the preprocessed markdown body for a group of Documents that
    share a file_id. Mutates each Document's `origin_char` in-place so
    downstream offset math (doc.origin_char + section.origin_char + ...)
    resolves to the right byte position in the merged file.

    For plain-text-like sources there is one Document per file and its
    origin_char stays at 0. For Day One JSON the ingestor emits one
    Document per entry and we concatenate them with date headings; each
    Document's origin_char becomes its start position in the merged file.
    """
    if len(group) == 1:
        body = group[0].content.rstrip() + "\n"
        group[0].origin_char = 0
        return body

    buf: list[str] = []
    cursor = 0
    for d in group:
        heading = d.title or d.id
        if d.date:
            heading = f"{heading} ({d.date})"
        prefix = f"## {heading}\n\n"
        buf.append(prefix)
        cursor += len(prefix)

        # The Document's content starts here in the merged file.
        d.origin_char = cursor

        suffix = d.content.rstrip() + "\n\n"
        buf.append(suffix)
        cursor += len(suffix)

    return "".join(buf).rstrip() + "\n"


# ═══ Chat-export parsers (ingestion-private) ═════════════════════════════════


def detect_json_format(parsed) -> SourceType | None:
    """Classify a parsed JSON top-level value. Returns None for shapes
    that should be skipped (e.g. the users.json roster file in a
    Claude.ai bundle), or for shapes that look like an unrecognized
    export. Day One is handled by the existing dispatcher and is not
    matched here — chat_exports is additive."""
    if isinstance(parsed, dict):
        # Single Claude.ai project metadata file.
        keys = parsed.keys()
        if {"name", "uuid", "prompt_template"}.issubset(keys) and "chat_messages" not in keys:
            return SourceType.CLAUDE_WEB_PROJECT
        return None

    if isinstance(parsed, list) and parsed:
        first = parsed[0]
        if not isinstance(first, dict):
            return None
        first_keys = first.keys()
        if {"chat_messages", "summary", "uuid", "name"}.issubset(first_keys):
            return SourceType.CLAUDE_WEB_CONVERSATION
        # ChatGPT canonical conversations.json: each item carries a
        # `mapping` dict keyed by node id plus a `title` field.
        if "mapping" in first_keys and "title" in first_keys:
            return SourceType.CHATGPT_CONVERSATION
        # Claude.ai users.json — PII roster, never corpus.
        if {"email_address", "uuid"}.issubset(first_keys) and "chat_messages" not in first_keys:
            return None
    return None


def detect_jsonl_format(first_line: str) -> SourceType | None:
    """Classify a JSONL file from its first line's keys. Order of the
    checks matters only insofar as shapes are distinguishable; the
    asserts are deliberately precise enough that ordering is moot."""
    try:
        d = json.loads(first_line)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    keys = set(d.keys())

    # Claude Code typed-prompt history: one entry per typed prompt,
    # always carries `display` + `project` + `sessionId` + `timestamp`.
    if {"display", "project", "sessionId", "timestamp"}.issubset(keys):
        return SourceType.CLAUDE_CODE_HISTORY

    # Claude Code per-session transcript: every line carries `type`
    # and `sessionId` but never `project` at top level (cwd is the
    # per-line field, not project).
    if {"type", "sessionId"}.issubset(keys) and "project" not in keys:
        return SourceType.CLAUDE_CODE_SESSION

    # Codex typed-prompt history: shape is exactly {session_id, text, ts}.
    if {"session_id", "text", "ts"}.issubset(keys):
        return SourceType.CODEX_HISTORY

    # Codex per-session transcript: every line is a {timestamp, type,
    # payload} envelope; payload.type carries the event sub-kind.
    if {"timestamp", "type", "payload"}.issubset(keys):
        return SourceType.CODEX_SESSION

    return None


# ═══ What a file is: refused at add ══════════════════════════════════════════
# Decided from the file's own content, beside the format detection it reuses;
# the app asks it before a file is added (`python -m engine.add_check`).

EMPTY = "empty file"
UNSUPPORTED = "unsupported file"


def refusal(path: Path) -> str | None:
    """Why ``path`` holds nothing this app reads, or None. Only a sure
    answer refuses: a file that can't be read or decoded is let through
    (reading it later fails, and is retried)."""
    try:
        if path.stat().st_size == 0:
            return EMPTY
        if path.suffix.lower() not in _TEXT_EXTS:
            return None
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return _content_refusal(path.suffix.lower(), content)


def _content_refusal(suffix: str, content: str) -> str | None:
    if not content.lstrip("﻿").strip():
        return EMPTY
    if suffix == ".json":
        try:
            parsed = json.loads(content)
        except ValueError:
            return None  # Day One tolerates some broken JSON: let it try
        day_one = isinstance(parsed, dict) and "entries" in parsed
        return None if day_one or detect_json_format(parsed) else UNSUPPORTED
    if suffix == ".jsonl":
        first = next(ln.strip() for ln in content.splitlines() if ln.strip())
        try:
            json.loads(first)
        except ValueError:
            return None  # a damaged record is not a known-other shape
        return None if detect_jsonl_format(first) else UNSUPPORTED
    return None


# ── Small helpers ─────────────────────────────────────────────────────────────

def _iso_date(ts, *, unit_seconds: bool = False) -> str:
    """Best-effort YYYY-MM-DD from a timestamp. Accepts ISO strings,
    integer/float epoch seconds, or epoch milliseconds. Heuristic: any
    numeric > 1e12 is treated as ms; pass unit_seconds=True to skip
    the heuristic when the source contract guarantees seconds."""
    if isinstance(ts, str) and ts:
        return ts[:10]
    try:
        n = float(ts)
    except (TypeError, ValueError):
        return ""
    if not unit_seconds and n > 1e12:
        n = n / 1000.0
    try:
        return datetime.fromtimestamp(n, tz=timezone.utc).date().isoformat()
    except (OSError, ValueError, OverflowError):
        return ""


_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _slug(s: str, limit: int = 60) -> str:
    """Conservative filesystem-safe slug for embedding bucket names in
    file_ids. Truncates to keep downstream IDs readable."""
    return _SLUG_RE.sub("_", s or "_")[:limit] or "_"


def _short_anchor(text: str, limit: int = 80) -> str:
    """First line of `text`, trimmed to a retrieval-friendly anchor."""
    first = (text.split("\n", 1)[0] if text else "").strip()
    return (first[:limit]).rstrip(".")


# ── Claude.ai web export ──────────────────────────────────────────────────────

def _claude_web_human_text(message: dict) -> str:
    """Extract typed text from one Claude.ai chat_message. The content
    field is either a list of {type:'text', text} blocks or absent
    with a top-level `text` field. Non-text blocks (attachments,
    images) are skipped."""
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text", "")
                if isinstance(t, str) and t.strip():
                    parts.append(t.strip())
    elif isinstance(content, str) and content.strip():
        parts.append(content.strip())
    if not parts:
        top = message.get("text", "")
        if isinstance(top, str) and top.strip():
            parts.append(top.strip())
    return "\n\n".join(parts)


def parse_claude_web_conversations(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    data = json.loads(content)
    if not isinstance(data, list):
        return []
    docs: list[Document] = []
    for idx, conv in enumerate(data):
        if not isinstance(conv, dict):
            continue
        name = (conv.get("name") or "").strip()
        summary = (conv.get("summary") or "").strip()
        uuid = conv.get("uuid", "")
        date = _iso_date(conv.get("created_at", ""))

        human_turns: list[str] = []
        for msg in conv.get("chat_messages") or []:
            if not isinstance(msg, dict):
                continue
            if msg.get("sender") != "human":
                continue
            txt = _claude_web_human_text(msg)
            if txt:
                human_turns.append(txt)

        if not human_turns and not name and not summary:
            continue

        body_parts: list[str] = []
        if name:
            body_parts.append(f"# {name}")
        if summary:
            body_parts.append(f"Summary: {summary}")
        if human_turns:
            body_parts.append("\n\n".join(human_turns))

        conv_short = uuid[:8] if uuid else f"{idx:03d}"
        docs.append(Document(
            id=f"{file_id}::conv_{conv_short}",
            source_path=str(path),
            source_type=SourceType.CLAUDE_WEB_CONVERSATION,
            content="\n\n".join(body_parts).strip(),
            title=name or f"Claude.ai conversation {conv_short}",
            date=date,
            file_id=file_id,
            metadata={
                "conversation_uuid": uuid,
                "n_human_turns": len(human_turns),
            },
        ))
    return docs


def parse_claude_web_project(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    data = json.loads(content)
    if not isinstance(data, dict):
        return []
    name = (data.get("name") or "").strip()
    description = (data.get("description") or "").strip()
    # `prompt_template` is the project-level custom instructions.
    instructions = (data.get("prompt_template") or "").strip()
    uuid = data.get("uuid", "")
    date = _iso_date(data.get("created_at", ""))

    parts: list[str] = []
    if name:
        parts.append(f"# Project: {name}")
    if description:
        parts.append(f"Description: {description}")
    if instructions:
        parts.append(f"Custom instructions:\n{instructions}")
    if not parts:
        return []

    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.CLAUDE_WEB_PROJECT,
        content="\n\n".join(parts).strip(),
        title=name or f"Claude.ai project {uuid[:8]}",
        date=date,
        file_id=file_id,
        metadata={"project_uuid": uuid},
    )]


# ── Claude Code per-session transcript ────────────────────────────────────────

def _claude_code_user_text(message: dict) -> str:
    """Pull the typed text from a Claude Code session `type=user`
    event's `message` payload. Two content shapes exist:
      - str  → the typed prompt itself
      - list → only `type=text` blocks count; `type=tool_result`
               blocks are tool I/O re-served as user-role messages
               and are dropped per the strip contract.
    """
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text", "")
                if isinstance(t, str) and t.strip():
                    parts.append(t.strip())
        return "\n\n".join(parts)
    return ""


def parse_claude_code_session(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    session_id = ""
    cwd = ""
    custom_title = ""
    typed: list[tuple[object, str]] = []  # (timestamp, text)

    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue

        if not session_id and isinstance(d.get("sessionId"), str):
            session_id = d["sessionId"]
        if not cwd and isinstance(d.get("cwd"), str):
            cwd = d["cwd"]

        t = d.get("type")
        if t == "custom-title":
            ct = d.get("customTitle")
            if isinstance(ct, str) and ct.strip():
                custom_title = ct.strip()
        elif t == "user":
            text = _claude_code_user_text(d.get("message") or {})
            if text:
                typed.append((d.get("timestamp", 0), text))
        # Everything else — assistant, attachment, file-history-snapshot,
        # last-prompt, pr-link, system, queue-operation, agent-name,
        # permission-mode — is bookkeeping or assistant/tool content
        # and is dropped per the strip contract.

    if not typed:
        return []

    typed.sort(key=lambda x: x[0] if isinstance(x[0], (int, float)) else 0)
    anchor = custom_title or _short_anchor(typed[0][1])
    date = _iso_date(typed[0][0])

    body_parts: list[str] = []
    if anchor:
        body_parts.append(f"# {anchor}")
    if cwd:
        body_parts.append(f"cwd: {cwd}")
    body_parts.append("\n\n".join(t for _, t in typed))

    short_sid = (session_id[:8] if session_id else file_id[:8])
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.CLAUDE_CODE_SESSION,
        content="\n\n".join(body_parts).strip(),
        title=anchor or f"Claude Code session {short_sid}",
        date=date,
        file_id=file_id,
        metadata={
            "session_id": session_id,
            "cwd": cwd,
            "n_typed_turns": len(typed),
        },
    )]


# ── Claude Code typed-prompt history ──────────────────────────────────────────

def _ts_month_key(ts) -> str:
    """YYYY-MM bucket key for a ms-epoch (Claude Code) or s-epoch
    (Codex) timestamp. Falls back to `unknown` for unparseable values
    so they cluster together rather than each becoming its own bucket."""
    if isinstance(ts, str) and len(ts) >= 7:
        return ts[:7]
    try:
        n = float(ts)
    except (TypeError, ValueError):
        return "unknown"
    if n > 1e12:
        n = n / 1000.0
    try:
        return datetime.fromtimestamp(n, tz=timezone.utc).strftime("%Y-%m")
    except (OSError, ValueError, OverflowError):
        return "unknown"


def parse_claude_code_history(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    """Cross-session firehose of typed prompts. One Document per
    calendar MONTH — per-project bucketing produced one Document per
    cwd, which fragments into hundreds of tiny units for any
    long-running BaseVault user. Month bucketing matches the Day One
    year-split precedent at the granularity history files actually
    move at (typed prompts span months, not years).

    Project context is preserved inline as a `[project] prompt` prefix
    on each entry, so the chunker / retrieval pipeline still sees the
    cwd anchor even though it no longer drives Document boundaries.

    `pastedContents` is dropped: per human call, it's overwhelmingly
    code/logs/doc fragments being worked WITH, not personal thought."""
    from collections import OrderedDict
    buckets: "OrderedDict[str, list[tuple[object, str, str]]]" = OrderedDict()

    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        display = d.get("display")
        if not isinstance(display, str) or not display.strip():
            continue
        project = d.get("project") or "_unknown"
        if not isinstance(project, str):
            project = "_unknown"
        ts = d.get("timestamp", 0)
        month_key = _ts_month_key(ts)
        buckets.setdefault(month_key, []).append((ts, project, display.strip()))

    if not buckets:
        return []

    docs: list[Document] = []
    for month_key in sorted(buckets.keys()):
        entries = buckets[month_key]
        entries.sort(key=lambda x: x[0] if isinstance(x[0], (int, float)) else 0)
        body = "\n\n".join(f"[{project}] {text}" for _, project, text in entries)
        first_ts = entries[0][0]
        date = _iso_date(first_ts)
        projects_seen = sorted({p for _, p, _ in entries})
        bucket_id = f"{file_id}::month_{month_key}"
        docs.append(Document(
            id=bucket_id,
            source_path=str(path),
            source_type=SourceType.CLAUDE_CODE_HISTORY,
            content=f"# Claude Code typed prompts — {month_key}\n\n{body}".strip(),
            title=f"Claude Code prompts {month_key}",
            date=date,
            file_id=bucket_id,
            metadata={
                "month": month_key,
                "projects": projects_seen,
                "n_prompts": len(entries),
                "origin_file_id": file_id,
            },
        ))
    return docs


# ── Codex per-session transcript ──────────────────────────────────────────────

def parse_codex_session(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    """Codex sessions carry two parallel user-side surfaces:
      - event_msg / payload.type=user_message  → clean typed prompt
      - response_item / payload.type=message,
        payload.role=user                      → the same prompts
                                                 replayed into model
                                                 context, with
                                                 synthetic
                                                 <environment_context>
                                                 blocks interleaved.
    Only the first is human-typed; the second is dropped to avoid the
    env-context injection leaking into corpus."""
    session_id = ""
    cwd = ""
    typed: list[tuple[object, str]] = []

    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        t = d.get("type")
        payload = d.get("payload") or {}
        if not isinstance(payload, dict):
            payload = {}

        if t == "session_meta":
            if not session_id and isinstance(payload.get("id"), str):
                session_id = payload["id"]
            if not cwd and isinstance(payload.get("cwd"), str):
                cwd = payload["cwd"]
            continue

        if t == "event_msg" and payload.get("type") == "user_message":
            msg = payload.get("message")
            if isinstance(msg, str) and msg.strip():
                typed.append((d.get("timestamp", ""), msg.strip()))

    if not typed:
        return []

    typed.sort(key=lambda x: x[0] if isinstance(x[0], str) else (
        x[0] if isinstance(x[0], (int, float)) else 0))
    first_ts = typed[0][0]
    date = _iso_date(first_ts, unit_seconds=True) if isinstance(first_ts, (int, float)) else _iso_date(first_ts)
    anchor = _short_anchor(typed[0][1])

    body_parts: list[str] = []
    if anchor:
        body_parts.append(f"# {anchor}")
    if cwd:
        body_parts.append(f"cwd: {cwd}")
    body_parts.append("\n\n".join(t for _, t in typed))

    short_sid = (session_id[:8] if session_id else file_id[:8])
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.CODEX_SESSION,
        content="\n\n".join(body_parts).strip(),
        title=anchor or f"Codex session {short_sid}",
        date=date,
        file_id=file_id,
        metadata={
            "session_id": session_id,
            "cwd": cwd,
            "n_typed_turns": len(typed),
        },
    )]


# ── Codex typed-prompt history ────────────────────────────────────────────────

def parse_codex_history(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    """Codex history carries no project / cwd field — only session_id
    + text + ts. Bucket by calendar MONTH (same coarsening rationale
    as Claude Code history); short session ids ride as inline prefixes
    so retrieval can still cluster within a session."""
    from collections import OrderedDict
    buckets: "OrderedDict[str, list[tuple[object, str, str]]]" = OrderedDict()

    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        text = d.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        sid = d.get("session_id") or "_unknown"
        if not isinstance(sid, str):
            sid = "_unknown"
        ts = d.get("ts", 0)
        month_key = _ts_month_key(ts)
        buckets.setdefault(month_key, []).append((ts, sid, text.strip()))

    if not buckets:
        return []

    docs: list[Document] = []
    for month_key in sorted(buckets.keys()):
        entries = buckets[month_key]
        entries.sort(key=lambda x: x[0] if isinstance(x[0], (int, float)) else 0)
        body = "\n\n".join(
            f"[session {sid[:8]}] {text}" for _, sid, text in entries)
        first_ts = entries[0][0]
        date = _iso_date(first_ts, unit_seconds=True)
        sessions_seen = sorted({s for _, s, _ in entries})
        bucket_id = f"{file_id}::month_{month_key}"
        docs.append(Document(
            id=bucket_id,
            source_path=str(path),
            source_type=SourceType.CODEX_HISTORY,
            content=f"# Codex typed prompts — {month_key}\n\n{body}".strip(),
            title=f"Codex prompts {month_key}",
            date=date,
            file_id=bucket_id,
            metadata={
                "month": month_key,
                "n_sessions": len(sessions_seen),
                "n_prompts": len(entries),
                "origin_file_id": file_id,
            },
        ))
    return docs


# ── ChatGPT web export ────────────────────────────────────────────────────────

def _chatgpt_user_text(message: dict) -> str:
    """Pull typed text from one ChatGPT message node. Content shape is
    {content_type, parts:[str, ...]} for plain-text turns; multimodal
    or tool turns use other content_types and are skipped."""
    if not isinstance(message, dict):
        return ""
    content = message.get("content") or {}
    if not isinstance(content, dict):
        return ""
    if content.get("content_type") not in (None, "text"):
        return ""
    parts = content.get("parts") or []
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for p in parts:
        if isinstance(p, str) and p.strip():
            texts.append(p.strip())
    return "\n\n".join(texts)


def parse_chatgpt_conversations(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    """ChatGPT export shape: top-level list of conversations, each
    with a `mapping` dict whose values are message nodes. We collect
    user-role messages, ignore branching (latest-write-wins per
    node-id is fine for v1; assistant-only branches are dropped by the
    role filter anyway), and sort by message create_time."""
    data = json.loads(content)
    if not isinstance(data, list):
        return []
    docs: list[Document] = []
    for idx, conv in enumerate(data):
        if not isinstance(conv, dict):
            continue
        title = (conv.get("title") or "").strip()
        conv_id = conv.get("conversation_id") or conv.get("id") or ""
        date = _iso_date(conv.get("create_time"), unit_seconds=True)
        mapping = conv.get("mapping") or {}
        if not isinstance(mapping, dict):
            mapping = {}

        typed: list[tuple[float, str]] = []
        for node in mapping.values():
            if not isinstance(node, dict):
                continue
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue
            author = msg.get("author") or {}
            if not isinstance(author, dict) or author.get("role") != "user":
                continue
            text = _chatgpt_user_text(msg)
            if not text:
                continue
            ct = msg.get("create_time")
            ct_val = float(ct) if isinstance(ct, (int, float)) else 0.0
            typed.append((ct_val, text))

        if not typed and not title:
            continue

        typed.sort(key=lambda x: x[0])
        body_parts: list[str] = []
        if title:
            body_parts.append(f"# {title}")
        if typed:
            body_parts.append("\n\n".join(t for _, t in typed))

        short = (conv_id[:8] if isinstance(conv_id, str) and conv_id else f"{idx:03d}")
        docs.append(Document(
            id=f"{file_id}::conv_{short}",
            source_path=str(path),
            source_type=SourceType.CHATGPT_CONVERSATION,
            content="\n\n".join(body_parts).strip(),
            title=title or f"ChatGPT conversation {short}",
            date=date,
            file_id=file_id,
            metadata={
                "conversation_id": conv_id,
                "n_typed_turns": len(typed),
            },
        ))
    return docs


# ── Dispatch entry points ─────────────────────────────────────────────────────

_JSON_PARSERS = {
    SourceType.CLAUDE_WEB_CONVERSATION: parse_claude_web_conversations,
    SourceType.CLAUDE_WEB_PROJECT: parse_claude_web_project,
    SourceType.CHATGPT_CONVERSATION: parse_chatgpt_conversations,
}

_JSONL_PARSERS = {
    SourceType.CLAUDE_CODE_SESSION: parse_claude_code_session,
    SourceType.CLAUDE_CODE_HISTORY: parse_claude_code_history,
    SourceType.CODEX_SESSION: parse_codex_session,
    SourceType.CODEX_HISTORY: parse_codex_history,
}


def parse_chat_json(
    path: Path, file_id: str, content: str,
) -> list[Document] | None:
    """Try the chat-export JSON parsers. Returns the Document list on
    a match, [] if a parser matched but emitted nothing, or None if
    the shape isn't one of ours (caller should fall back to Day One
    or skip)."""
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return None
    src = detect_json_format(parsed)
    if src is None:
        return None
    parser = _JSON_PARSERS.get(src)
    if parser is None:
        return None
    return parser(path, file_id, content)


def parse_chat_jsonl(
    path: Path, file_id: str, content: str,
) -> list[Document]:
    """Dispatch a .jsonl file to the right chat parser based on its
    first non-empty line. Returns [] for an unrecognized JSONL — the
    caller already accepted .jsonl as a supported ext, so an unknown
    shape silently drops (mirroring the existing .json behaviour for
    non-Day-One JSON)."""
    first_line = ""
    for line in content.splitlines():
        if line.strip():
            first_line = line.strip()
            break
    if not first_line:
        return []
    src = detect_jsonl_format(first_line)
    if src is None:
        return []
    parser = _JSONL_PARSERS.get(src)
    if parser is None:
        return []
    return parser(path, file_id, content)


# ═══ Deterministic ingestion: format detection, parsers, ingest() ════════════


# Runner injects _log_write here via runner._patch_llm_calls so ingest
# warnings (skipped files, failed PDFs, etc.) land in run.log instead
# of being lost to stdout. Falls back to plain print() for CLI / test
# invocations that never touched the runner.
_runner_log = None


def _log(msg: str) -> None:
    if _runner_log is not None:
        try:
            _runner_log(msg)
            return
        except Exception:
            pass
    try:
        print(msg, flush=True)
    except BrokenPipeError:
        pass


MAX_FILE_SIZE = 40 * 1024 * 1024  # 40 MB




_IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".heic", ".heif",
    ".bmp", ".tiff", ".webp", ".gif",
}


# Rough size estimate (in bytes) of an image's transcribed text OR a
# PDF/DOCX's extracted text. Used in the pre-ingest stats-from-paths
# path so binary-format files (where on-disk size doesn't reflect
# text content) don't blow up the chunk-count estimate. A 50MB PDF
# might have ~10kB of actual extracted text; using its file size as
# a token proxy would 10–50× the estimate.
_PRE_SCAN_BINARY_TEXT_BYTES = 10_000


PipelineStats = dict  # type alias — see schema in docstrings below
"""Stats shape (the contract — pre and post ingestion):

  {
    "n_images":     int,        # vision est_calls
    "n_text_files": int,        # non-image documents
    "text_bytes":   int,        # sum of text content across ALL
                                # documents (image transcripts +
                                # text-file content + extracted
                                # PDF/DOCX text). Tokens proxy =
                                # text_bytes / 3.
    "n_splits":     int | None, # splitter output count (post-ingest
                                # only — None pre-ingest, since the
                                # splitter hasn't run yet). When
                                # present, drives the extract
                                # est_calls directly.
    "chunk_cap":    int,        # token cap per extract chunk
    "n_topics":     int,        # active topic taxonomy size
  }

Two producers, one shape:
  pipeline_stats_from_paths(paths, ...)  → pre-ingest, fake stats
                                            from file stat() walks
  pipeline_stats_from_docs(docs, n_splits, ...) → post-ingest,
                                            real stats from parsed
                                            Documents + splitter
                                            output

The estimator that consumes these dicts lives in `progress.py`
(`progress.estimate_pipeline`) — workload projection sits next to
`FALLBACK_SECONDS_PER_CALL` / `PARALLELISM_PER_STAGE` rather than
adjacent to its inputs. Adding a new producer (resume from
checkpoint, say) = write a function that returns the same dict shape.
"""


def pipeline_stats_from_paths(
    paths, chunk_cap: int = 30_000, n_topics: int | None = None,
) -> dict:
    """Pre-ingest pipeline stats. Walks `paths` (stat + zip
    namelist; no file content read) and returns a `PipelineStats`
    dict. Synthesis rules:
      - Image / PDF / DOCX: contributes `_PRE_SCAN_BINARY_TEXT_BYTES`
        (10kB) to `text_bytes`. File size on disk doesn't reflect
        text content for these formats.
      - Text formats (md / txt / json): real on-disk byte size.
      - Zips: peek namelist + member sizes recursively.
    `n_splits` is None — splitter hasn't run yet.
    """
    from pathlib import Path
    n_images = 0
    n_text_files = 0
    text_bytes = 0

    def _account(sfx: str, byte_size: int) -> None:
        nonlocal n_images, n_text_files, text_bytes
        if sfx in _IMAGE_EXTS:
            n_images += 1
            text_bytes += _PRE_SCAN_BINARY_TEXT_BYTES
        elif sfx in {".pdf", ".docx", ".doc"}:
            n_text_files += 1
            text_bytes += _PRE_SCAN_BINARY_TEXT_BYTES
        elif sfx in _TEXT_EXTS:
            n_text_files += 1
            text_bytes += byte_size

    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        files = [path] if path.is_file() else (
            [c for c in path.rglob("*") if c.is_file()])
        for child in files:
            sfx = child.suffix.lower()
            if sfx == ".zip":
                try:
                    with zipfile.ZipFile(child) as zf:
                        for info in zf.infolist():
                            inner_sfx = Path(info.filename).suffix.lower()
                            _account(inner_sfx, info.file_size)
                except Exception:
                    pass
            else:
                try:
                    size = child.stat().st_size
                except OSError:
                    continue
                _account(sfx, size)

    if n_topics is None:
        from engine.progress import _default_n_topics
        n_topics = _default_n_topics()
    return {
        "n_images": n_images,
        "n_text_files": n_text_files,
        "text_bytes": text_bytes,
        "n_splits": None,           # splitter hasn't run yet
        "chunk_cap": chunk_cap,
        "n_topics": n_topics,
    }


def pipeline_stats_from_docs(
    docs,
    n_splits: int | None = None,
    chunk_cap: int = 30_000,
    n_topics: int | None = None,
) -> dict:
    """Post-ingest pipeline stats. Same `PipelineStats` shape as
    `pipeline_stats_from_paths`, just sourced from parsed Documents
    + splitter output. `n_splits` is `sum(parents.values())` — the
    splitter's chunk count, which equals the real extract est_calls."""
    n_images = sum(1 for d in docs if d.source_type == SourceType.IMAGE)
    n_text_files = sum(
        1 for d in docs if d.source_type != SourceType.IMAGE)
    # Sum of REAL content lengths across all docs (image transcripts
    # + text-file content + extracted PDF/DOCX text).
    text_bytes = sum(len(d.content) for d in docs)
    if n_topics is None:
        from engine.progress import _default_n_topics
        n_topics = _default_n_topics()
    return {
        "n_images": n_images,
        "n_text_files": n_text_files,
        "text_bytes": text_bytes,
        "n_splits": n_splits,
        "chunk_cap": chunk_cap,
        "n_topics": n_topics,
    }



_TEXT_EXTS = {".txt", ".md", ".markdown", ".json", ".jsonl"}

_BINARY_SUPPORTED = {".pdf", ".docx", ".doc", ".zip"}

SUPPORTED_EXTS = _IMAGE_EXTS | _TEXT_EXTS | _BINARY_SUPPORTED

# Explicitly excluded — not "unknown", deliberately skipped
_EXCLUDED_EXTS = {".html", ".htm"}




# ── Format detection ──────────────────────────────────────────────────────────

_WHATSAPP_LINE = re.compile(
    r"^\[?\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}(:\d{2})?\s*(AM|PM)?\]?\s+.+?:"
)


# ── Text parsers ──────────────────────────────────────────────────────────────
#
# All parsers take a `file_id`: a short, stable identifier for the file that
# becomes Document.id. For files ingested directly it's the basename; for
# files inside a picked directory it's the path relative to that directory;
# for files inside a zip it's `outer.zip::inner/path`. This keeps downstream
# IDs readable (doc IDs, section IDs, chunk IDs, evidence refs) without
# embedding the user's absolute filesystem path.


def _parse_whatsapp(path: Path, file_id: str, content: str) -> list[Document]:
    content = re.sub(r"<Media omitted>\n?", "", content)
    content = re.sub(r"\u200e", "", content)  # LTR mark
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.WHATSAPP,
        content=content.strip(),
        title=path.stem,
    )]


def _parse_md_file(path: Path, file_id: str, content: str) -> list[Document]:
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.MD_FILE,
        content=content.strip(),
        title=path.stem,
    )]


def _parse_txt(path: Path, file_id: str, content: str) -> list[Document]:
    if _WHATSAPP_LINE.search(content[:2000]):
        return _parse_whatsapp(path, file_id, content)
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.TXT,
        content=content.strip(),
        title=path.stem,
    )]


# ── Day One JSON ──────────────────────────────────────────────────────────────

def _dayone_default_location(entries: list[dict]) -> str | None:
    from collections import Counter
    from datetime import datetime, timezone, timedelta

    cutoff = datetime.now(timezone.utc) - timedelta(days=90)
    counts: Counter = Counter()
    for e in entries:
        raw_date = e.get("creationDate", "")
        try:
            created = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
        except ValueError:
            continue
        if created >= cutoff:
            loc = e.get("location") or {}
            city = loc.get("localityName", "").strip()
            if city:
                counts[city] += 1
    return counts.most_common(1)[0][0] if counts else None


def _dayone_clean_text(text: str) -> str:
    text = re.sub(r"\\([^\\])", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _dayone_local_date(creation_date: str, tz_name: str | None) -> str:
    """Return the local calendar date string (YYYY-MM-DD) for a Day One entry.

    Falls back to the raw UTC date slice when tz_name is missing or unrecognised.
    """
    from datetime import datetime, timezone
    try:
        dt_utc = datetime.fromisoformat(creation_date.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return creation_date[:10]
    if tz_name:
        try:
            from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
            return dt_utc.astimezone(ZoneInfo(tz_name)).date().isoformat()
        except (ZoneInfoNotFoundError, KeyError):
            pass
    return dt_utc.astimezone(timezone.utc).date().isoformat()


def _split_dayone_file_id(file_id: str, year_key: str) -> str:
    if "." in file_id.rsplit("::", 1)[-1]:
        stem, ext = file_id.rsplit(".", 1)
        return f"{stem}-{year_key}.{ext}"
    return f"{file_id}-{year_key}"


def _parse_dayone_json(path: Path, file_id: str, content: str) -> list[Document]:
    try:
        import json5  # type: ignore
        data = json5.loads(content)
    except ImportError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", content)
        data = json.loads(cleaned)

    # Day One always serialises as a dict-with-entries; any other shape
    # (list / scalar) lands here only when the chat_exports sniff
    # declined and the JSON is genuinely something else (e.g. a
    # Claude.ai users.json roster). Silently skip rather than blow up.
    if not isinstance(data, dict):
        return []

    entries = data.get("entries", [])
    default_location = _dayone_default_location(entries)

    # Bucket text-bearing entries by year (from creationDate). Entries with
    # no parseable creationDate go into a synthetic "undated" bucket — the
    # alternative is silent data loss, which is worse than a small extra
    # source file. Empty buckets never form because entries with no text
    # are skipped before bucketing.
    from collections import OrderedDict
    buckets: "OrderedDict[str, list[tuple[dict, str]]]" = OrderedDict()
    for entry in entries:
        text = _dayone_clean_text(entry.get("text", ""))
        if not text:
            continue
        raw_date = entry.get("creationDate", "")
        local_date = _dayone_local_date(raw_date, entry.get("timeZone"))
        try:
            year_key = str(int(local_date[:4]))
        except (ValueError, TypeError):
            year_key = "undated"
        buckets.setdefault(year_key, []).append((entry, text))

    if not buckets:
        return []

    # The original filename remains the "hot" bucket new entries land in
    # (Day One re-syncs append to the original on disk), so it keeps the
    # most recent year of journaling + any undated entries. Older years
    # are pulled out into archive subfiles for navigability. Most-recent
    # year = max numeric year present; undated always rides with the
    # original regardless of whether a year bucket exists.
    year_only_keys = [k for k in buckets if k != "undated"]
    home_year_key = max(year_only_keys) if year_only_keys else None

    # Group entries by their final destination file_id. Multiple source
    # buckets (the home year + undated) can land in the same destination,
    # so we collect first and enumerate per-destination so entry indices
    # stay unique within each emitted file.
    final_groups: "OrderedDict[str, list[tuple[dict, str, bool]]]" = OrderedDict()
    for year_key in sorted(buckets.keys(), key=lambda k: (k == "undated", k)):
        is_home = (year_key == home_year_key) or (year_key == "undated")
        dest_file_id = file_id if is_home else _split_dayone_file_id(file_id, year_key)
        for entry, text in buckets[year_key]:
            final_groups.setdefault(dest_file_id, []).append((entry, text, is_home))

    docs = []
    for dest_file_id, items in final_groups.items():
        for entry_idx, (entry, text, is_home) in enumerate(items):
            date = _dayone_local_date(entry.get("creationDate", ""), entry.get("timeZone"))
            uuid = entry.get("uuid", "")
            tags = entry.get("tags", [])

            loc = entry.get("location") or {}
            city = loc.get("localityName", "").strip()
            country = loc.get("country", "").strip()
            location = f"{city}, {country}".strip(", ") if city else None
            if location and city == default_location:
                location = None

            # Full Day One UUID is preserved in metadata for reverse lookups;
            # the id uses a short entry index so logs and intermediate paths
            # stay readable.
            metadata: dict = {"uuid": uuid}
            if tags:
                metadata["tags"] = tags
            if location:
                metadata["location"] = location
            if not is_home:
                # Traceability back to the pre-split source so a fact's
                # evidence anchor on a split-out historical year can still
                # surface "originally from <X>".
                metadata["origin_file_id"] = file_id

            docs.append(Document(
                id=f"{dest_file_id}::entry_{entry_idx:03d}",
                source_path=str(path),
                source_type=SourceType.DAYONE_JSON,
                content=text,
                title=f"Journal {date}",
                date=date,
                file_id=dest_file_id,
                metadata=metadata,
            ))
    return docs


# ── Binary parsers ────────────────────────────────────────────────────────────

def _parse_pdf(path: Path, file_id: str) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))  # a file it can't parse raises: retried
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    content = "\n\n".join(pages).strip()
    if not content:
        _log(f"  PDF has no extractable text (likely scanned), skipping: {path}")
        return []
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.PDF,
        content=content,
        title=path.stem,
    )]


def _parse_docx(path: Path, file_id: str) -> list[Document]:
    from docx import Document as DocxDocument

    # Opened here, so a read that fails raises as itself (python-docx,
    # given a path, turns it into "package not found"); so does a file it
    # can't parse, a partial download say: the job fails and is retried.
    with open(path, "rb") as fh:
        doc = DocxDocument(fh)
    content = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if not content.strip():
        return []
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.DOCX,
        content=content.strip(),
        title=path.stem,
    )]


def _parse_image(path: Path, file_id: str, vision_mode: Mode = Mode.TEE) -> list[Document]:
    """Emit a placeholder image Document; defer the actual vision
    transcription to the runner's dedicated vision stage
    (`vision.describe_images_all`).

    Pre-refactor, this parser invoked `describe_image` synchronously
    inside the ingestor's per-file ThreadPoolExecutor — which made
    vision calls fan out concurrently across N worker threads. The
    scheduler can't pace concurrent same-stage dispatches via
    `run_stage` (exclusive `_stage_active` lock), so vision was
    forced into a bypass that dropped the gate entirely. Lifting
    dispatch into a runner-level stage with one
    `scheduler.run_stage("vision", producer)` call across all
    image docs restores pacing without re-introducing the
    concurrency bug; matches the shape of every other stage.

    The Document carries `metadata["_pending_vision"] = True` and
    `metadata["_vision_mode"] = vision_mode.value` so the runner's
    vision stage can identify which docs need transcription and
    under which mode (the vision mode must match the pipeline's
    trust boundary; the runner threads the same value the ingestor
    received).
    """
    return [Document(
        id=file_id,
        source_path=str(path),
        source_type=SourceType.IMAGE,
        content="",
        title=path.stem,
        metadata={
            "_pending_vision": True,
            "_vision_mode": vision_mode.value,
        },
    )]


# ── Zip handler — recursive ───────────────────────────────────────────────────

def _parse_zip(path: Path, file_id: str, vision_mode: Mode = Mode.TEE) -> list[Document]:
    """
    Extract a zip, recursively ingest every inner file, then CONCATENATE the
    parsed inner contents into a SINGLE Document keyed on the zip itself
    (``id``/``source_path`` = the zip, NOT ``zip::inner``). One zip = one
    vault file: no per-inner explosion into separate file_ids/state dirs — so
    the tree shows the zip, not N phantom entries, and the fast→full handoff
    resolves the zip by its own ``source_path`` instead of failing to find N
    derived inner ids.

    Inner files are ingested first (not raw byte-concatenated) so PDFs (text
    extracted at parse) and nested zips (which collapse the same way, via
    recursion through ``_ingest_file``) contribute their text. Each inner doc's
    text is prefixed with a ``----- <rel> -----`` header, and its
    ``[start, len)`` region within the concatenated content is recorded in
    ``metadata["inner_boundaries"]``. The splitter derives per-split inner-file
    offsets from it so timeprop can reset date propagation at each inner-file
    boundary; it is otherwise not persisted past ingestion or consumed by
    extraction for evidence attribution (a hook for a future "which inner file
    did this come from" mapping), and the ``----- <rel> -----`` headers keep
    the origin legible in the text meanwhile.

    LIMITATION — images inside a zip are NOT supported: their vision
    transcription is deferred to a later pipeline stage, so an inner image has
    no text at parse time and there is no per-image Document to fill in later
    (the zip is one concatenated Document). Such inner images are skipped (with
    a log line), not silently transcribed. A zip is for bundled text/PDF
    exports; drop images in as standalone files if they need transcription.
    """
    tmpdir = tempfile.mkdtemp(prefix="bvvault_zip_")
    try:
        tmppath = Path(tmpdir)
        with zipfile.ZipFile(path) as zf:  # a broken archive raises: retried
            zf.extractall(tmppath)

        children = [
            c for c in sorted(tmppath.rglob("*"))
            if c.is_file()
            and not c.name.startswith("._")
            and "__MACOSX" not in c.parts
        ]

        if not children:
            return []

        def _process(child: Path) -> tuple[Path, list[Document]]:
            rel = child.relative_to(tmppath)
            inner_file_id = f"{file_id}::{rel}"
            try:
                inner_docs = _ingest_file(
                    child, vision_mode=vision_mode, file_id=inner_file_id)
            except Exception as e:  # a bad member of a sound archive
                _log(f"  Warning: could not read {rel} in {path}: {e}")
                inner_docs = []
            return child, inner_docs

        n_workers = min(len(children), max_workers(vision_mode))
        results: dict[Path, list[Document]] = {}
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_process, c) for c in children]
            for f in as_completed(futures):
                child, inner_docs = f.result()
                results[child] = inner_docs

        # Concatenate inner contents in deterministic (sorted-path) order.
        # For the common per-date export (`2010-06-17…txt`, …) sorted == chrono.
        parts: list[str] = []
        boundaries: list[dict] = []
        inner_types: set[SourceType] = set()
        offset = 0
        for child in children:
            rel = str(child.relative_to(tmppath))
            for d in results.get(child) or []:
                text = d.content or ""
                if not text:
                    # An inner image carries no text at parse time (vision is
                    # deferred) and there is no per-image Document to fill in
                    # later — the zip is one concatenated Document. Skip it
                    # explicitly rather than pretend it was transcribed.
                    if d.source_type == SourceType.IMAGE:
                        _log(f"  Zip {path.name}: skipping inner image {rel} — "
                             f"images inside a zip aren't transcribed under "
                             f"concatenation (unsupported)")
                    continue
                header = f"----- {rel} -----\n"
                parts.append(header)
                offset += len(header)
                boundaries.append({
                    "path": rel,
                    "start": offset,          # index of `text` within content
                    "len": len(text),
                    "source_type": d.source_type.value,
                    "date": d.date or "",
                })
                parts.append(text)
                offset += len(text)
                parts.append("\n\n")
                offset += 2
                inner_types.add(d.source_type)

        if not boundaries:
            return []

        # Inherit the inner source_type when the bundle is homogeneous (a zip
        # of WhatsApp logs stays WHATSAPP); mixed bundles fall back to TXT.
        source_type = (next(iter(inner_types)) if len(inner_types) == 1
                       else SourceType.TXT)
        return [Document(
            id=file_id,
            source_path=str(path),
            source_type=source_type,
            content="".join(parts),
            title=path.stem,
            file_id=file_id,
            origin_char=0,
            metadata={
                "origin_zip": str(path),
                "inner_boundaries": boundaries,
                "inner_count": len(boundaries),
            },
        )]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ── File dispatcher ───────────────────────────────────────────────────────────

def _ingest_file(
    path: Path,
    vision_mode: Mode = Mode.TEE,
    file_id: str | None = None,
) -> list[Document]:
    """
    Parse one file into Documents. `file_id` is a short stable identifier
    (e.g. basename or relative path from the picked input dir) that becomes
    Document.id. Defaults to the file basename.
    """
    suffix = path.suffix.lower()
    if file_id is None:
        file_id = path.name

    # Size gate — drop files larger than MAX_FILE_SIZE. A file that can't
    # be read (here or below) raises: the job fails and is retried, rather
    # than completing as a file that holds nothing.
    size = path.stat().st_size
    if size > MAX_FILE_SIZE:
        _log(f"  Skipping {path.name}: {size / 1024 / 1024:.1f} MB > {MAX_FILE_SIZE // (1024 * 1024)} MB limit")
        return []

    # Explicit exclusion
    if suffix in _EXCLUDED_EXTS:
        _log(f"  Skipping excluded format: {path.name}")
        return []

    # Whitelist — everything else drops
    if suffix not in SUPPORTED_EXTS:
        _log(f"  Skipping unsupported format: {path.name}")
        return []

    # Dispatch
    if suffix == ".zip":
        return _parse_zip(path, file_id, vision_mode=vision_mode)

    if suffix == ".pdf":
        return _parse_pdf(path, file_id)

    if suffix in (".docx", ".doc"):
        return _parse_docx(path, file_id)

    if suffix in _IMAGE_EXTS:
        return _parse_image(path, file_id, vision_mode=vision_mode)

    # Text-based formats
    content = path.read_text(encoding="utf-8", errors="replace")

    if suffix in (".md", ".markdown"):
        return _parse_md_file(path, file_id, content)
    if suffix == ".txt":
        return _parse_txt(path, file_id, content)
    if suffix == ".json":
        # Shape-sniff: chat-export parsers get first crack; Day One is
        # the fallback so existing journal exports keep working with
        # no change. An unrecognized JSON shape drops silently — same
        # behaviour the Day One parser produced before for non-journal
        # JSON (returned [] on missing `entries`).
        chat_docs = parse_chat_json(path, file_id, content)
        if chat_docs is not None:
            return chat_docs
        return _parse_dayone_json(path, file_id, content)
    if suffix == ".jsonl":
        return parse_chat_jsonl(path, file_id, content)

    # Should not reach here given SUPPORTED_EXTS whitelist above
    return []


def _ingest_dir(path: Path, vision_mode: Mode = Mode.TEE) -> list[Document]:
    """Ingest every file in a directory tree, in parallel. Hidden entries
    and links below it are left out: see engine.folder_walk.

    Each file's `file_id` is its path relative to the selected input dir,
    so a file at `data/daily_insights/insights_2025-12-08.txt` (when `data/`
    is picked) gets file_id `daily_insights/insights_2025-12-08.txt` — no
    absolute path leakage, but subdirectory context preserved.
    """
    from engine.folder_walk import walk_folder

    from engine.folder_walk import UNREADABLE

    children, skipped = walk_folder(path)
    unread = [p for p, why in skipped if why == UNREADABLE]
    if unread:
        # A partial read is never presented as the whole folder.
        _log(f"  Warning: {path} was read only in part; {len(unread)} "
             f"item(s) could not be read: "
             + ", ".join(str(p.relative_to(path)) for p in unread))
    if not children:
        return []

    def _one(child: Path) -> list[Document]:
        try:
            rel = child.relative_to(path)
            file_id = str(rel)
        except ValueError:
            file_id = child.name
        try:
            return _ingest_file(child, vision_mode=vision_mode, file_id=file_id)
        except Exception as e:  # one bad file never sinks the folder
            _log(f"  Warning: could not read {child}: {e}")
            return []

    docs = []
    n_workers = min(len(children), max_workers(vision_mode))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(_one, c) for c in children]
        for f in as_completed(futures):
            docs.extend(f.result())
    return docs


# ── Public API ────────────────────────────────────────────────────────────────

def ingest(input_path: str | Path, vision_mode: Mode = Mode.TEE,
           file_id: str | None = None) -> list[Document]:
    """
    Ingest a file or directory. Returns a list of Document objects.

    vision_mode controls which LLM provider transcribes images. Defaults
    to Mode.TEE (the attested production route). ``file_id`` keys a single
    file's documents (default: its name).
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")

    if path.is_dir():
        docs = _ingest_dir(path, vision_mode=vision_mode)
    else:
        docs = _ingest_file(path, vision_mode=vision_mode, file_id=file_id)

    _log(f"Ingested {len(docs)} document(s) from {path}")
    return docs


def _ingestion_marker_documents(run_dir: Path) -> list[dict]:
    """The `documents` manifest the ingestion stage persisted to
    stages/00-ingestion/phase_1_marker.json, or [] when the marker is
    absent / unreadable.

    Written on every fresh run before extraction and never rewritten
    by a resume, so it is the resume-DURABLE record of what was
    ingested — unlike the documents/<file_id>.md snapshots, which only
    exist if `preprocess()` ran this run dir's original fresh pass.
    Both the resume-point chunk-coverage gate and the snapshotless
    chunk-source reload key off this so a legacy / snapshotless /
    split-multi-source run dir is caught, not whitelisted."""
    marker = run_dir / "stages" / "00-ingestion" / "phase_1_marker.json"
    if not marker.is_file():
        return []
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    docs = payload.get("documents") if isinstance(payload, dict) else None
    return docs if isinstance(docs, list) else []


# ═══ Runner segment (the stage's slice of a full pipeline run) ═══


def acquire_documents(ctx, paths, pre_estimate):
    """Root INPUT ACQUISITION for a fresh pipeline run (not phase
    logic): pre-scan progress registration + the parallel file
    ingest/parse. Vision, preprocess and the files manifest are the
    ingestion PHASE's work inside the one Job.run; their persistence
    rides ingestion_stage_hooks. Returns raw all_docs (pending-vision
    markers intact) or None after marking the run terminal (no usable
    inputs)."""
    all_docs = []
    # Pre-scan + register stages BEFORE _log_stage("ingest") so the
    # ingest tick already carries the correct total (otherwise the bar
    # renders 0/0 → ?% until the first vision call re-emits). Real
    # per-stage numbers replace these post-split via the extraction
    # boundary hook.
    if ctx.progress_tracker is not None:
        from engine.progress import PIPELINE_STAGES as _PIPELINE_STAGES
        for _stage_name in _PIPELINE_STAGES:
            _est = pre_estimate.get(_stage_name, 1)
            if _est <= 0:
                continue
            ctx.progress_tracker.register_stage(
                _stage_name,
                ctx.extras["stage_model_map"].get(_stage_name, "?"),
                _est,
            )
    ctx.log_stage("ingest")
    ctx.emit()
    # Parallel fan-out across the top-level paths so a picker selection
    # of N files doesn't parse one-at-a-time; directories recurse via
    # ingest()'s own pool. Vision ctx.mode MUST match pipeline ctx.mode.
    from concurrent.futures import ThreadPoolExecutor as _TPE
    from engine.budgets import max_workers as _mw
    if len(paths) == 1:
        all_docs.extend(ingest(paths[0], vision_mode=ctx.mode))
    else:
        n_ingest_workers = min(len(paths), _mw(ctx.mode))
        with _TPE(max_workers=n_ingest_workers) as _ex:
            _futs = [
                _ex.submit(ingest, p, vision_mode=ctx.mode)
                for p in paths
            ]
            # In selection order, not finish order: documents without a
            # date keep this order into the prompts, so the same selection
            # must give the same prompts (and cache hits) every run.
            for _f in _futs:
                all_docs.extend(_f.result())
    ctx.log_write(f"Ingested {len(all_docs)} document(s)")

    if not all_docs:
        if paths:
            msg = (
                f"All {len(paths)} input(s) were skipped — see warnings above "
                f"for per-file reasons. Pipeline cannot proceed with zero documents."
            )
        else:
            msg = "No documents found"
        print(json.dumps({"stage": "error", "message": msg}), flush=True)
        ctx.log_write(f"ERROR: {msg}")
        ctx.mark_run_terminal("failed", error=msg)
        return None
    return all_docs

def ingestion_stage_hooks(ctx) -> dict:
    """Root persistence for the ingestion boundary of the one Job.run:
    vision narration, the documents marker, preprocess/manifest logs.
    (Preprocess + manifest themselves are the phase's work — it exports
    preprocessed_files / manifest_pos in state.)"""

    def _vision_planned(n: int) -> None:
        ctx.log_write(
            f"Vision: transcribing {n} image(s) via the scheduler"
        )

    def _ingestion_done(out_state: dict) -> None:
        failed = out_state.get("vision_failed", [])
        n_pending = len(out_state.get("images", []))
        for d in failed:
            reason = (
                d.metadata.get("_vision_error")
                or d.metadata.get("_vision_skip_reason")
                or "unknown"
            )
            ctx.log_write(
                f"  Image vision failed for {d.source_path}: {reason}"
            )
        if n_pending:
            ctx.log_write(
                f"Vision: kept {n_pending - len(failed)} of "
                f"{n_pending} image transcriptions"
            )
        docs = out_state.get("all_docs", [])
        ctx.log_write(
            f"Preprocessed {len(out_state.get('preprocessed_files', []))} "
            f"file(s) to stages/00-ingestion/documents/"
        )
        # Phase 1 marker — the manifest of generated documents.
        ctx.dump("stages/00-ingestion/phase_1_marker.json", {
            "documents": [
                {"id": d.id, "source_path": d.source_path,
                 "source_type": d.source_type.value, "content_len": len(d.content),
                 "title": d.title, "date": d.date, "file_id": d.file_id}
                for d in docs
            ],
        })
        ctx.log_write(
            f"Files manifest: {out_state.get('manifest_reconciled', 0)} file(s) "
            f"reconciled, {out_state.get('manifest_entries_total', 0)} total entries"
        )

    return {
        "preprocess_dir": str(ctx.run_dir / "stages" / "00-ingestion"),
        "on_vision_planned": _vision_planned,
        "on_stage_done": {PhaseName.INGESTION_VISION: _ingestion_done},
    }
