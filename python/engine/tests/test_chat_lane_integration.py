"""Integration regression guard for #1070 (two local scheduler lanes).

Opt-in (``@pytest.mark.integration``): drives the REAL local schedulers
with the REAL mlx model, so it is skipped unless the configured local
model is downloaded and the backend is mlx. It reproduces the freeze the
checked-in unit tests can only assert the mechanism of:

  - control  : a chat submitted on the STAGE scheduler (the pre-#1070
               single-lane world) blocks behind the in-flight stage.
  - two-lane : a chat on its OWN scheduler (_LOCAL_CHAT_SCHEDULER) reaches
               the generation owner mid-stage and preempts at token
               granularity, so its TTFT is a fraction of the control's.

and confirms one model stays resident throughout (no second concurrent
generation / no double residency). Guards the headline against a future
owner/scheduler regression silently un-fixing the freeze.

Also guarded: a chat turn's lookup (its query embed) doesn't wait for the
stage call in flight; a chat sent while a stage call is reading a long
prompt answers within a piece of that read, and during a phone photo's
read within a layer of its encoding; reading in pieces leaves text and
photo output byte-identical to mlx-vlm's own one-step read; a chat
cutting into a photo's description doesn't change it; and a warm chat
call reads only its own conversation, at its own positions.
"""
import threading
import time
from types import SimpleNamespace

import pytest

import engine.mlx_provider as mp
import engine.models as models
from engine.models import Mode, local_backend, local_model_id
from kernel.abstractions import LlmCall
from kernel.enums import PhaseName

pytestmark = pytest.mark.integration


def _require_local_model():
    if local_backend() != "mlx":
        pytest.skip("two-lane repro needs the mlx backend")
    if not mp.mlx_model_dir(local_model_id()).exists():
        pytest.skip(f"local model {local_model_id()} not downloaded")


def _require_piece_read_model():
    """The piece reader runs only on the models it was measured on; on any
    other, these tests would compare the one-step read with itself."""
    _require_local_model()
    if local_model_id() not in mp._PIECE_READ_MODELS:
        pytest.skip(f"{local_model_id()} keeps the one-step read")


class _CM:
    def register_call(self, call, sched):
        return True

    def is_skipped(self, call):
        return False

    def aborted(self):
        return False


def _env(spec, phase):
    return SimpleNamespace(
        model_spec=spec,
        # The kernel scheduler orders its queue by ``phase.priority()``; one
        # call per lane at a time here, so any constant serves.
        phase=SimpleNamespace(name=lambda: phase, priority=lambda: 0),
        cancellation_manager=_CM(),
        llm_hooks=[],
    )


def _call(cid, content, handler=None, max_tokens=220):
    return LlmCall(
        id=cid, messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens, previous_call_id="", context=None,
        stream_handler=handler,
    )


_STAGE_PROMPT = ("Write a detailed 250-word description of a busy harbor at "
                 "dawn, with many specific sensory details.")
_CHAT_PROMPT = "Reply with exactly one short friendly sentence."


def _wait(event, what, timeout=240):
    """Bounded wait on a boundary signal; a signal that never comes means
    the run measured nothing, so it fails outright."""
    if not event.wait(timeout):
        pytest.fail(f"test invalid: {what} did not happen within {timeout}s")


def _warm(spec):
    """Load the model so load time isn't charged to a measurement, and
    check it really answered."""
    resp = spec.scheduler().run(
        _call("warm", "hi", max_tokens=16),
        _env(spec, PhaseName.EXTRACTION_LLM), False,
    ).result(timeout=240)
    assert resp.payload, "test invalid: the warmup call produced no text"


def _chat_ttft_during_stage(stage_spec, chat_scheduler, chat_env_spec):
    """Fire a stage generation, wait until it is decoding (its first token
    has streamed), then submit a chat on ``chat_scheduler`` and return
    (chat TTFT seconds, stage-was-live)."""
    chat_first = {}
    stage_decoding = threading.Event()

    stage_fut = stage_spec.scheduler().run(
        _call("stage", _STAGE_PROMPT, lambda seg: stage_decoding.set()),
        _env(stage_spec, PhaseName.EXTRACTION_LLM), False,
    )
    # A streamed token proves the stage call reached the model and is
    # generating; a pending future alone does not (it may still be held
    # by the lane's dispatch spacing, letting the chat run first).
    _wait(stage_decoding, "the stage call's first token")
    time.sleep(0.5)  # a little way into the decode
    stage_live = not stage_fut.done()
    submit = time.monotonic()
    chat_fut = chat_scheduler.run(
        _call("chat", _CHAT_PROMPT,
              lambda seg: chat_first.setdefault("t", time.monotonic())),
        _env(chat_env_spec, PhaseName.CHAT), False,
    )
    chat_resp = chat_fut.result(timeout=180)
    stage_fut.result(timeout=180)
    assert chat_resp.payload and "t" in chat_first, "chat produced no text"
    return chat_first["t"] - submit, stage_live


def test_chat_lane_fixes_stage_freeze_and_keeps_one_resident_model():
    _require_local_model()
    chat_spec = models.chat_spec_for_mode(Mode.LOCAL)
    stage_spec = models.spec_for_stage(PhaseName.EXTRACTION_LLM, Mode.LOCAL)
    # Two distinct lanes (the wiring the unit test also pins).
    assert chat_spec.scheduler() is not stage_spec.scheduler()

    _warm(stage_spec)

    # Two-lane: chat on its own scheduler reaches the owner mid-stage.
    two_lane, stage_live_two = _chat_ttft_during_stage(
        stage_spec, chat_spec.scheduler(), chat_spec
    )
    # Control: chat on the STAGE scheduler serializes behind the stage.
    same_lane, stage_live_same = _chat_ttft_during_stage(
        stage_spec, stage_spec.scheduler(), stage_spec
    )

    assert stage_live_two and stage_live_same, (
        "test invalid: the stage generation must still be in flight when the "
        "chat is submitted (raise the stage prompt length if this flakes)"
    )
    # The control MUST reproduce the freeze — chat waits seconds for the
    # stage — or the test isn't proving anything.
    assert same_lane > 2.0, (
        f"control did not reproduce the freeze (same-lane TTFT {same_lane:.2f}s)"
    )
    # The fix: the own-lane chat is a small fraction of the blocked control.
    assert two_lane < same_lane / 3, (
        f"two-lane chat not clearly unblocked: {two_lane:.2f}s vs control "
        f"{same_lane:.2f}s"
    )
    assert two_lane < 2.0, f"two-lane chat TTFT unexpectedly high: {two_lane:.2f}s"

    # One resident model throughout: the owner holds a single bundle for the
    # configured model — never a second co-resident generation/model.
    bundle = mp._owner._bundle
    assert bundle is not None and bundle[5] == local_model_id()


def _long_journal(words=5200):
    """Synthetic journal text, ~7.7k tokens on the shipped 16 GB model:
    long enough that reading it takes tens of seconds."""
    import random

    rnd = random.Random(7)
    names = ["Alice", "Bob", "Carol", "Dan", "Erin", "Frank"]
    places = ["the harbor office", "the north depot", "the library annex",
              "the clinic", "the bakery"]
    acts = ["met with", "called", "emailed", "reviewed notes from",
            "planned a trip with", "paid back"]
    out, n = [], 0
    while n < words:
        s = (f"On day {rnd.randint(1, 28)} {rnd.choice(names)} "
             f"{rnd.choice(acts)} {rnd.choice(names)} at {rnd.choice(places)} "
             f"about item {rnd.randint(100, 999)}, spending "
             f"{rnd.randint(5, 95)} minutes and noting {rnd.randint(1, 40)} "
             f"open questions.")
        out.append(s)
        n += len(s.split())
    return " ".join(out)


def _lookup_then_chat(embed_env, chat_spec, stage_spec):
    """Fire a stage generation and wait until it is decoding, then run a
    chat turn's lookup (its query embed under ``embed_env``, through the
    chat job's own embed step) followed by its chat call. Returns (seconds
    from the lookup to the chat's first token, stage-was-live)."""
    from engine.jobs.chat_job import ChatJob

    embed = ChatJob(None, Mode.LOCAL).bind_query_embed(embed_env)
    chat_first = {}
    stage_decoding = threading.Event()
    stage_fut = stage_spec.scheduler().run(
        _call("stage", _STAGE_PROMPT, lambda seg: stage_decoding.set()),
        _env(stage_spec, PhaseName.EXTRACTION_LLM), False,
    )
    _wait(stage_decoding, "the stage call's first token")
    time.sleep(0.5)  # a little way into the decode
    stage_live = not stage_fut.done()
    submit = time.monotonic()
    vectors = embed(["search_query: when did Alice last meet Bob"])
    chat_resp = chat_spec.scheduler().run(
        _call("chat", _CHAT_PROMPT,
              lambda seg: chat_first.setdefault("t", time.monotonic())),
        _env(chat_spec, PhaseName.CHAT), False,
    ).result(timeout=180)
    stage_fut.result(timeout=180)
    assert len(vectors) == 1 and vectors[0], "lookup produced no vector"
    assert chat_resp.payload and "t" in chat_first, "chat produced no text"
    return chat_first["t"] - submit, stage_live


def test_chat_lookup_is_not_queued_behind_a_stage_call():
    """A chat that looks something up during an extraction: the lookup's
    query embed must not wait for the stage call in flight. Control: the
    same lookup under a pipeline env (the shared lane, where pipeline and
    ingestion embeddings stay) does wait for it."""
    _require_local_model()
    import engine.host as host
    from engine.env import build_env
    from engine.jobs.chat_job import ChatJob

    chat_spec = models.chat_spec_for_mode(Mode.LOCAL)
    stage_spec = models.spec_for_stage(PhaseName.EXTRACTION_LLM, Mode.LOCAL)
    _warm(stage_spec)
    chat_env = host._build_chat_env(Mode.LOCAL)  # what a chat turn runs under
    pipeline_env = build_env(Mode.LOCAL, caching=False)
    # Load the embedder outside the measurement.
    ChatJob(None, Mode.LOCAL).bind_query_embed(chat_env)(["search_query: hi"])
    # Let every lane's dispatch spacing lapse before each run.
    lapse = max(stage_spec.scheduler().seconds_between_requests,
                chat_spec.scheduler().seconds_between_requests) + 0.5

    time.sleep(lapse)
    fixed, live_fixed = _lookup_then_chat(chat_env, chat_spec, stage_spec)
    time.sleep(lapse)
    control, live_control = _lookup_then_chat(pipeline_env, chat_spec, stage_spec)

    assert live_fixed and live_control, (
        "test invalid: the stage generation must still be in flight when the "
        "lookup is sent")
    assert control > 2.0, (
        f"control did not reproduce the wait (shared-lane lookup {control:.2f}s)")
    assert fixed < control / 3, (
        f"chat lookup not clearly unblocked: {fixed:.2f}s vs control "
        f"{control:.2f}s")
    assert fixed < 2.0, f"chat lookup to first token took {fixed:.2f}s"


def test_chat_lane_answers_during_a_long_prompt_read(monkeypatch):
    _require_piece_read_model()
    chat_spec = models.chat_spec_for_mode(Mode.LOCAL)
    stage_spec = models.spec_for_stage(PhaseName.EXTRACTION_LLM, Mode.LOCAL)
    _warm(stage_spec)

    # Test-only boundary signal: the owner's first step on the long call is
    # its prompt read, so entering that step means the read has begun.
    reading = threading.Event()
    real_advance = mp._GenerationOwner._advance

    def advance(self, req):
        if req.call.id == "stage-long":
            reading.set()
        return real_advance(self, req)

    monkeypatch.setattr(mp._GenerationOwner, "_advance", advance)

    stage_first = {}
    chat_first = {}
    prompt = ("Extract every dated event from the journal below as a bullet "
              "list.\n\n" + _long_journal())
    stage_fut = stage_spec.scheduler().run(
        _call("stage-long", prompt,
              lambda seg: stage_first.setdefault("t", time.monotonic()),
              max_tokens=32),
        _env(stage_spec, PhaseName.EXTRACTION_LLM), False,
    )
    _wait(reading, "the long stage call's prompt read")
    time.sleep(0.5)  # a little way into a read that takes tens of seconds
    submit = time.monotonic()
    chat_resp = chat_spec.scheduler().run(
        _call("chat", _CHAT_PROMPT,
              lambda seg: chat_first.setdefault("t", time.monotonic())),
        _env(chat_spec, PhaseName.CHAT), False,
    ).result(timeout=300)
    stage_resp = stage_fut.result(timeout=300)

    # Validity: both answered, the prompt really is long, and the stage was
    # still reading it (no token out yet) when the chat was sent.
    assert chat_resp.payload and "t" in chat_first, "chat produced no text"
    assert "t" in stage_first, "stage produced no text"
    assert stage_resp.prompt_tokens >= 6000, (
        f"test invalid: prompt only {stage_resp.prompt_tokens} tokens")
    assert stage_first["t"] > submit, (
        "test invalid: the stage call had finished reading before the chat "
        "was sent")
    # The read yields to chat between 512-token pieces, so a chat waits for
    # at most the rest of one piece (~2.5 s on the shipped 16 GB model) plus
    # its own short read — not the ~36 s of the whole prompt.
    ttft = chat_first["t"] - submit
    print(f"chat first token {ttft:.2f}s into a {stage_resp.prompt_tokens}-token read")
    assert ttft < 4.0, f"chat waited {ttft:.1f}s behind the prompt read"


def test_reading_in_pieces_gives_the_same_output(monkeypatch):
    """A stage call's output is byte-identical whether its prompt is read in
    pieces or in mlx-vlm's own single step, at sizes below, near and well
    above mlx-vlm's own 2,048-token chunk size."""
    _require_piece_read_model()
    stage_spec = models.spec_for_stage(PhaseName.EXTRACTION_LLM, Mode.LOCAL)
    _warm(stage_spec)
    real_reader = mp._read_in_pieces

    def one_step(model, processor, prompt, gen_kwargs):
        from mlx_vlm import stream_generate
        return stream_generate(model, processor, prompt, **gen_kwargs)

    def run(prompt):
        return stage_spec.scheduler().run(
            _call("same-output", prompt, max_tokens=120),
            _env(stage_spec, PhaseName.EXTRACTION_LLM), False,
        ).result(timeout=300)

    for words in (650, 2000, 5200):
        prompt = ("Extract every dated event from the journal below as a "
                  "bullet list.\n\n" + _long_journal(words))
        monkeypatch.setattr(mp, "_read_in_pieces", one_step)
        before = run(prompt)
        monkeypatch.setattr(mp, "_read_in_pieces", real_reader)
        after = run(prompt)
        assert before.payload, f"test invalid: no output at {words} words"
        assert after.prompt_tokens == before.prompt_tokens
        assert after.payload == before.payload, (
            f"output changed at {before.prompt_tokens} prompt tokens")


def test_with_the_drafter_the_final_prompt_token_follows_the_read(monkeypatch):
    """With the MTP drafter on, the token the piece reader hands over to
    mlx-vlm is read at the position right after the read prefix, as in
    mlx-vlm's own read, not at position 0."""
    _require_piece_read_model()
    stage_spec = models.spec_for_stage(PhaseName.EXTRACTION_LLM, Mode.LOCAL)
    _warm(stage_spec)
    model, _, drafter = mp._owner._bundle[:3]
    if drafter is None:
        pytest.skip("no drafter on this machine: the hand-over needs no position")
    inner = model.language_model.model
    real_call = type(inner).__call__
    seen = []

    def record(self, inputs, *args, position_ids=None, **kwargs):
        if self is inner and position_ids is not None:
            seen.append((inputs.shape[-1], int(position_ids.reshape(-1)[0].item())))
        return real_call(self, inputs, *args, position_ids=position_ids, **kwargs)

    monkeypatch.setattr(type(inner), "__call__", record)
    resp = stage_spec.scheduler().run(
        _call("position", "Extract every dated event from the journal below as "
              "a bullet list.\n\n" + _long_journal(2000), max_tokens=40),
        _env(stage_spec, PhaseName.EXTRACTION_LLM), False,
    ).result(timeout=300)
    assert resp.payload, "test invalid: no output"
    n = resp.prompt_tokens
    pieces = (n - 1 + mp._READ_PIECE_TOKENS - 1) // mp._READ_PIECE_TOKENS
    assert [p for _, p in seen[:pieces]] == [
        i * mp._READ_PIECE_TOKENS for i in range(pieces)], seen[:pieces]
    assert seen[pieces] == (1, n - 1), seen[pieces:pieces + 3]
    print(f"\nhand-over token read at position {seen[pieces][1]} of a {n}-token prompt")


def test_a_warm_chat_turn_reads_only_its_own_conversation(monkeypatch):
    """Two chat calls share a system preamble and differ in their notes. The
    second restarts where the preamble ends, from the state the model had
    there: its new tokens are read at the positions after the preamble (the
    drafter on), and it answers from its own notes, as a cold read does."""
    _require_piece_read_model()
    spec = models.chat_spec_for_mode(Mode.LOCAL)
    _warm(models.spec_for_stage(PhaseName.EXTRACTION_LLM, Mode.LOCAL))
    model = mp._owner._bundle[0]
    reuse = mp._owner._bundle[6]
    assert isinstance(reuse, mp._ChatReuse)
    reuse.take([])  # start from nothing saved

    rules = ("You answer questions about a personal notes vault. Use only the "
             "Context block of the latest message. If the Context does not "
             "say, answer 'not stated'. Keep answers short and plain. ")
    preamble = {"role": "system", "content": rules * 40}

    def turn(cid, word, city):
        content = (f"Context:\n- The garden shed code word is {word}.\n"
                   f"- In March, Ilie visited {city}.\n"
                   "- The boiler was serviced on 2 February.\n"
                   "\nQuestion: What is the garden shed code word? "
                   "Answer with the word only.")
        call = LlmCall(id=cid, messages=[preamble, {"role": "user", "content": content}],
                       max_tokens=12, previous_call_id="", context=None,
                       stream_handler=None)
        return spec.scheduler().run(call, _env(spec, PhaseName.CHAT), False).result(timeout=300)

    cold = turn("cold", "GRANITE", "Tallinn")
    turn("turn1", "ORCHID", "Porto")

    inner = model.language_model.model
    real_call = type(inner).__call__
    seen = []

    def record(self, inputs, *args, position_ids=None, cache=None, **kwargs):
        if self is inner and position_ids is not None:
            offset = next((c.offset for c in cache or [] if c.is_trimmable()), -1)
            seen.append((inputs.shape[-1], int(position_ids.reshape(-1)[0].item()),
                         int(offset)))
        return real_call(self, inputs, *args, position_ids=position_ids, cache=cache,
                         **kwargs)

    monkeypatch.setattr(type(inner), "__call__", record)
    warm = turn("turn2", "GRANITE", "Tallinn")
    monkeypatch.setattr(type(inner), "__call__", real_call)

    assert "GRANITE" in cold.payload.upper(), cold.payload
    assert "GRANITE" in warm.payload.upper() and "ORCHID" not in warm.payload.upper(), \
        warm.payload
    n = warm.prompt_tokens
    restart = seen[0][2]
    assert 0 < restart < n - 1, seen[:3]
    # Every token is read at its own place: the first after the preamble at
    # the preamble's length, and the final one, handed over, at n - 1.
    assert seen[0][1] == restart, seen[:3]
    assert (1, n - 1, n - 1) in seen, seen[:6]
    print(f"\nwarm turn restarted at {restart} of {n} tokens; "
          f"cold {cold.duration:.2f}s, warm {warm.duration:.2f}s; "
          f"answers {cold.payload!r} / {warm.payload!r}")


def _synthetic_photo(path, size):
    """A synthetic photo: numbered note lines on the left, colored shapes on
    the right — text to transcribe and shapes to describe."""
    import random

    from PIL import Image, ImageDraw

    rnd = random.Random(3)
    w, h = size
    img = Image.new("RGB", size, (236, 228, 210))
    d = ImageDraw.Draw(img)
    for i in range(25):
        d.text((w // 40, h // 30 + i * h // 28),
               f"Note {i}: Alice to call Bob about order {1000 + 7 * i} on Friday",
               fill=(0, 0, 0))
    for _ in range(40):
        x, y = rnd.randint(w // 2, w - 60), rnd.randint(0, h - 60)
        d.rectangle([x, y, x + rnd.randint(20, w // 8), y + rnd.randint(20, h // 8)],
                    fill=tuple(rnd.randint(30, 220) for _ in range(3)))
    img.save(path, "JPEG", quality=90)
    return path


def _photo_content(path):
    import base64

    from engine.phases.ingestion import _DEFAULT_VISION_PROMPT

    b64 = base64.b64encode(open(path, "rb").read()).decode()
    return [{"type": "text", "text": _DEFAULT_VISION_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]


def _vision_call(spec, cid, content, handler=None, max_tokens=200):
    return spec.scheduler().run(
        _call(cid, content, handler, max_tokens=max_tokens),
        _env(spec, PhaseName.INGESTION_VISION), False,
    )


def test_reading_a_photo_in_pieces_gives_the_same_description(monkeypatch, tmp_path):
    """A photo's description is byte-identical whether the photo is read in
    pieces (its encoding layer by layer, then 2,048-token pieces) or in
    mlx-vlm's own single step."""
    _require_piece_read_model()
    vis = models.spec_for_stage(PhaseName.INGESTION_VISION, Mode.LOCAL)
    _warm(vis)
    photo = _photo_content(_synthetic_photo(tmp_path / "photo.jpg", (1600, 1200)))
    real_reader = mp._read_in_pieces

    def one_step(model, processor, prompt, gen_kwargs):
        from mlx_vlm import stream_generate
        return stream_generate(model, processor, prompt, **gen_kwargs)

    monkeypatch.setattr(mp, "_read_in_pieces", one_step)
    before = _vision_call(vis, "photo-once", photo).result(timeout=600)
    monkeypatch.setattr(mp, "_read_in_pieces", real_reader)
    after = _vision_call(vis, "photo-pieces", photo).result(timeout=600)
    assert before.payload, "test invalid: no description"
    assert before.prompt_tokens > 2049, (
        f"test invalid: photo only {before.prompt_tokens} tokens, read in one piece")
    assert after.prompt_tokens == before.prompt_tokens
    assert after.payload == before.payload


def test_a_chat_cutting_into_a_photo_leaves_its_description_unchanged(tmp_path):
    """A chat that runs partway through a photo's description doesn't change
    it: the photo gets its own position state back after the chat."""
    _require_piece_read_model()
    chat_spec = models.chat_spec_for_mode(Mode.LOCAL)
    vis = models.spec_for_stage(PhaseName.INGESTION_VISION, Mode.LOCAL)
    _warm(vis)
    photo = _photo_content(_synthetic_photo(tmp_path / "photo.jpg", (1600, 1200)))
    alone = _vision_call(vis, "photo-alone", photo).result(timeout=600)

    decoding = threading.Event()
    fut = _vision_call(vis, "photo-cut", photo, lambda seg: decoding.set())
    _wait(decoding, "the photo's first token", timeout=600)
    time.sleep(1.0)  # a little way into its description
    assert not fut.done(), "test invalid: the photo finished before the chat"
    chat = chat_spec.scheduler().run(
        _call("chat", _CHAT_PROMPT, max_tokens=40),
        _env(chat_spec, PhaseName.CHAT), False,
    ).result(timeout=300)
    cut = fut.result(timeout=600)
    assert alone.payload and chat.payload
    assert cut.payload == alone.payload


def test_chat_answers_during_a_phone_photo_read(monkeypatch, tmp_path):
    """A chat sent while a 12 MP photo is being encoded answers within a
    layer of the encoding, not after the ~3-minute read."""
    _require_piece_read_model()
    chat_spec = models.chat_spec_for_mode(Mode.LOCAL)
    vis = models.spec_for_stage(PhaseName.INGESTION_VISION, Mode.LOCAL)
    _warm(vis)
    photo = _photo_content(_synthetic_photo(tmp_path / "phone.jpg", (4032, 3024)))
    reading = threading.Event()
    real_advance = mp._GenerationOwner._advance

    def advance(self, req):
        if req.call.id == "photo-read":
            reading.set()
        return real_advance(self, req)

    monkeypatch.setattr(mp._GenerationOwner, "_advance", advance)
    photo_first, chat_first = {}, {}
    fut = _vision_call(vis, "photo-read", photo,
                       lambda seg: photo_first.setdefault("t", time.monotonic()),
                       max_tokens=16)
    _wait(reading, "the photo's read")
    time.sleep(5.0)  # into the encoding, which takes about two minutes
    submit = time.monotonic()
    chat = chat_spec.scheduler().run(
        _call("chat", _CHAT_PROMPT,
              lambda seg: chat_first.setdefault("t", time.monotonic())),
        _env(chat_spec, PhaseName.CHAT), False,
    ).result(timeout=600)
    resp = fut.result(timeout=900)
    assert chat.payload and "t" in chat_first and "t" in photo_first
    assert resp.prompt_tokens >= 10000, (
        f"test invalid: photo only {resp.prompt_tokens} tokens")
    assert photo_first["t"] > submit, "test invalid: the photo read was over"
    # At most the rest of one encoder layer (~4.3 s) plus the chat's own read.
    ttft = chat_first["t"] - submit
    print(f"chat first token {ttft:.2f}s into a {resp.prompt_tokens}-token photo read; "
          f"photo's first token {photo_first['t'] - submit:.1f}s after the chat was sent")
    assert ttft < 7.0, f"chat waited {ttft:.1f}s behind the photo read"
