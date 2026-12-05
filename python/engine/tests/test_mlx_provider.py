"""Regression tests for ``engine.mlx_provider.MlxProvider`` (mlx-vlm,
generation-owner architecture).

Invariants pinned here:

  1. Text generation streams through, counts tokens, and maps
     ``finish_reason == "length"`` → ``CAP_HIT`` (the kernel's cap
     contract).
  2. Multimodal content-part messages are split: text flattens into the
     templated messages, image data URLs become temp files handed to
     ``stream_generate`` — vision runs on the SAME resident model, no
     second backend.
  3. The MTP drafter is attached exactly when its snapshot exists AND the
     target is the qwen3.5-9b family; otherwise generation runs plain.
"""
import base64
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from kernel.abstractions import LlmCall, LlmStatus
from kernel.enums import PhaseName


class _FakeStream:
    """Records the kwargs of the last ``stream_generate`` call and yields
    well-formed chunks so ``run`` completes cleanly."""

    def __init__(self, finish_reason="stop"):
        self.kwargs = None
        self.calls = []  # kwargs of every invocation, in order (for concurrency pins)
        self.finish_reason = finish_reason

    def __call__(self, model, processor, prompt, **kwargs):
        self.kwargs = {"model": model, "processor": processor, "prompt": prompt, **kwargs}
        self.calls.append(self.kwargs)
        yield SimpleNamespace(text="he", prompt_tokens=3, generation_tokens=1, finish_reason=None)
        yield SimpleNamespace(
            text="llo", prompt_tokens=3, generation_tokens=2, finish_reason=self.finish_reason
        )


def _install_fake_mlx_vlm(monkeypatch, stream, drafter_loads=True):
    """Register a fake ``mlx_vlm`` package tree in ``sys.modules``."""
    pkg = ModuleType("mlx_vlm")
    pkg.load = lambda path: ("MODEL", "PROC")
    pkg.stream_generate = stream
    pkg.PromptCacheState = _FakePromptCacheState
    prompt_utils = ModuleType("mlx_vlm.prompt_utils")

    def apply_chat_template(processor, config, messages, **kwargs):
        apply_chat_template.last = {"messages": messages, **kwargs}
        return "TEMPLATED"

    prompt_utils.apply_chat_template = apply_chat_template
    speculative = ModuleType("mlx_vlm.speculative")

    def load_drafter(path, kind=None, **kwargs):
        if not drafter_loads:
            raise ValueError("corrupt drafter")
        return ("DRAFTER", kind)

    speculative.load_drafter = load_drafter
    pkg.prompt_utils = prompt_utils
    pkg.speculative = speculative
    monkeypatch.setitem(sys.modules, "mlx_vlm", pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", prompt_utils)
    monkeypatch.setitem(sys.modules, "mlx_vlm.speculative", speculative)
    return prompt_utils.apply_chat_template


class _FakePromptCacheState:
    """Sentinel stand-in for mlx_vlm.PromptCacheState — identity is what the
    tests assert on (attached / not attached / same object reused)."""

    def __init__(self):
        self.cache = None
        self.token_ids = None


def _provider_env(monkeypatch, tmp_path, model_id, drafter_present):
    import engine.mlx_provider as mp
    from engine.models import drafter_for_model

    model_dir = tmp_path / "models" / model_id
    model_dir.mkdir(parents=True)
    if drafter_present:
        pairing = drafter_for_model(model_id)
        assert pairing is not None, "test asked for a drafter on a drafterless model"
        (tmp_path / "models" / pairing[0]).mkdir(parents=True)
    monkeypatch.setattr(
        mp, "mlx_model_dir", lambda mid: tmp_path / "models" / mid
    )
    # fresh owner state per test (module-global daemon caches the bundle)
    monkeypatch.setattr(mp._owner, "_bundle", None)
    # deterministic regardless of the chip the tests run on
    monkeypatch.setattr(mp, "_chip_supports_mtp", True)
    env = SimpleNamespace(
        model_spec=SimpleNamespace(model=lambda: model_id),
        phase=SimpleNamespace(name=lambda: PhaseName.EXTRACTION_LLM),
    )
    return mp.MlxProvider(), env


def _call(messages, handler=None):
    return LlmCall(
        id="c1",
        messages=messages,
        max_tokens=128,
        previous_call_id="",
        context=None,
        stream_handler=handler,
    )


def test_text_stream_tokens_and_cap_hit(monkeypatch, tmp_path):
    stream = _FakeStream(finish_reason="length")
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    seen = []
    resp = provider.run(_call([{"role": "user", "content": "hi"}], seen.append), env)
    assert resp.exception is None
    assert resp.payload == "hello"
    assert seen == ["he", "llo"]
    assert resp.prompt_tokens == 3 and resp.completion_tokens == 2
    assert resp.status == LlmStatus.CAP_HIT
    # no drafter snapshot → plain decoding
    assert "draft_model" not in stream.kwargs


def _chat_env(monkeypatch, tmp_path, model_id):
    provider, env = _provider_env(monkeypatch, tmp_path, model_id, drafter_present=False)
    env.phase = SimpleNamespace(name=lambda: PhaseName.CHAT)
    return provider, env


def test_chat_prefix_cache_wired_for_chat(monkeypatch, tmp_path):
    # A PromptCacheState is threaded into stream_generate for the CHAT phase so
    # the next turn reuses the common prefix (static preamble + carried history).
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _chat_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit")
    provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert isinstance(stream.kwargs["prompt_cache_state"], _FakePromptCacheState)


def test_chat_prefix_cache_reused_across_turns(monkeypatch, tmp_path):
    # The SAME state object rides two sequential chat turns — that persistence
    # is what lets turn 2 warm-start on turn 1's KV.
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _chat_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit")
    provider.run(_call([{"role": "user", "content": "hi"}]), env)
    provider.run(_call([{"role": "user", "content": "hi again"}]), env)
    assert stream.calls[-1]["prompt_cache_state"] is stream.calls[-2]["prompt_cache_state"]


def test_prefix_cache_bypassed_for_every_job_phase(monkeypatch, tmp_path):
    # PIN (human ruling on #1056): every local-mode pipeline JOB call takes
    # the full-prefill, byte-deterministic path — no prompt_cache_state — so
    # eval fixtures / datasets stay reproducible. Only CHAT gets reuse. Assert
    # across ALL non-chat LLM phases so a future phase can't silently cache.
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    job_phases = [p for p in PhaseName if p.does_llm_call() and p != PhaseName.CHAT]
    assert job_phases  # guard: the pin must actually exercise something
    for ph in job_phases:
        env.phase = SimpleNamespace(name=lambda ph=ph: ph)
        provider.run(_call([{"role": "user", "content": "hi"}]), env)
        assert "prompt_cache_state" not in stream.kwargs, f"{ph} must prefill cold"


def test_chat_prefix_cache_not_shared_across_concurrent_generations(monkeypatch, tmp_path):
    # RISK CORE (#1055 owner interleaves generations): the PromptCacheState is
    # mutated in place, so at most ONE live chat generation may hold it. While a
    # first chat generation owns the lease, a second concurrent chat generation
    # must prefill cold (no state) rather than share a mutable cache.
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _chat_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit")
    # One completed run loads the bundle + prefix cache and releases the lease.
    provider.run(_call([{"role": "user", "content": "warm"}]), env)
    owner = mp._owner
    assert owner._chat_prefix_busy is False

    mid = "mlx-community/Qwen3.5-9B-4bit"
    r1 = mp._GenRequest(call=_call([{"role": "user", "content": "a"}]), model_id=mid, is_chat=True)
    r2 = mp._GenRequest(call=_call([{"role": "user", "content": "b"}]), model_id=mid, is_chat=True)
    owner._start(r1)  # takes the lease
    assert owner._chat_prefix_busy is True and r1.owns_chat_prefix is True
    owner._start(r2)  # lease held → no state for the concurrent generation
    assert r2.owns_chat_prefix is False
    next(r1.gen)  # first token runs the fake body → records kwargs
    next(r2.gen)
    assert "prompt_cache_state" in stream.calls[-2]
    assert "prompt_cache_state" not in stream.calls[-1]
    # releasing r1 frees the lease for the next turn
    owner._finish(r1, None)
    assert owner._chat_prefix_busy is False


def test_prefill_cache_disabled_by_env(monkeypatch, tmp_path):
    # PREFILL_CACHE=0 (the cache-off A/B leg) attaches no cache even for chat.
    monkeypatch.setenv("PREFILL_CACHE", "0")
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _chat_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit")
    provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert "prompt_cache_state" not in stream.kwargs


def test_multimodal_parts_become_images_and_flat_text(monkeypatch, tmp_path):
    stream = _FakeStream()
    template = _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    b64 = base64.b64encode(b"not-a-real-png").decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "transcribe this"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }
    ]
    # capture the temp image paths while they exist (run() deletes them after);
    # patching the instance's __call__ won't intercept (callable dispatch goes
    # through the type), so swap the module attr for a wrapping function
    captured = {}

    def wrapper(model, processor, prompt, **kwargs):
        captured["images"] = list(kwargs.get("image") or [])
        captured["exists"] = [Path(p).exists() for p in captured["images"]]
        return stream(model, processor, prompt, **kwargs)

    monkeypatch.setattr(sys.modules["mlx_vlm"], "stream_generate", wrapper)
    resp = provider.run(_call(messages), env)
    assert resp.exception is None
    assert template.last["messages"] == [{"role": "user", "content": "transcribe this"}]
    assert template.last["num_images"] == 1
    assert len(captured["images"]) == 1 and captured["exists"] == [True]
    # temp files are cleaned up after the call
    assert not Path(captured["images"][0]).exists()


def test_drafter_attached_only_with_snapshot_and_qwen(monkeypatch, tmp_path):
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=True
    )
    resp = provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert resp.exception is None
    assert stream.kwargs["draft_model"] == "DRAFTER"
    assert stream.kwargs["draft_kind"] == "mtp"
    assert stream.kwargs["draft_block_size"] == 3


def test_gemma_tier_uses_its_own_drafter_and_block(monkeypatch, tmp_path):
    # every catalog tier pairs with its own drafter; e4b's measured
    # optimum block differs from qwen's (4 vs 3)
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/gemma-4-e4b-it-4bit", drafter_present=True
    )
    resp = provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert resp.exception is None
    assert stream.kwargs["draft_model"] == "DRAFTER"
    assert stream.kwargs["draft_block_size"] == 4


def test_drafter_skipped_for_non_catalog_model(monkeypatch, tmp_path):
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/some-other-model-4bit", drafter_present=False
    )
    resp = provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert resp.exception is None
    assert "draft_model" not in stream.kwargs


def test_corrupt_drafter_fails_loud_with_remedy(monkeypatch, tmp_path):
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream, drafter_loads=False)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=True
    )
    resp = provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert resp.payload is None
    assert isinstance(resp.exception, RuntimeError)
    assert "re-download" in str(resp.exception)


def test_drafter_gated_off_on_m1_chips(monkeypatch, tmp_path):
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=True
    )
    # measured: M1-class compute loses 5-13% with speculation — gate stays shut
    monkeypatch.setattr(mp, "_chip_supports_mtp", False)
    resp = provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert resp.exception is None
    assert "draft_model" not in stream.kwargs


def test_vision_calls_never_carry_the_drafter(monkeypatch, tmp_path):
    # vision + speculative decoding hangs mlx-vlm; multimodal calls must
    # run plain even when the drafter is loaded
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=True
    )
    b64 = base64.b64encode(b"img").decode()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "transcribe"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}]
    resp = provider.run(_call(messages), env)
    assert resp.exception is None
    assert "draft_model" not in stream.kwargs
    # and a text call right after still speculates
    resp2 = provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert resp2.exception is None
    assert stream.kwargs["draft_model"] == "DRAFTER"


def test_chat_preempts_inflight_stage_generation(monkeypatch, tmp_path):
    """A chat call arriving mid-stage-generation must finish FIRST while
    the stage generation stays suspended, then the stage completes with an
    intact payload — the "chat never waits for a big job" contract."""
    import threading
    import time as _t

    order = []

    def slow_stage_stream(model, processor, prompt, **kwargs):
        for i in range(40):
            _t.sleep(0.01)
            tag = "S" if "stage" in str(prompt) else "C"
            order.append(tag)
            yield SimpleNamespace(
                text=tag, prompt_tokens=1, generation_tokens=i + 1, finish_reason=None
            )

    pkg = ModuleType("mlx_vlm")
    pkg.load = lambda path: ("MODEL", "PROC")
    pkg.stream_generate = slow_stage_stream
    prompt_utils = ModuleType("mlx_vlm.prompt_utils")
    prompt_utils.apply_chat_template = (
        lambda processor, config, messages, **kw: "stage" if "stage" in str(messages) else "chat"
    )
    speculative = ModuleType("mlx_vlm.speculative")
    speculative.load_drafter = lambda path, kind=None, **kw: ("DRAFTER", kind)
    pkg.prompt_utils = prompt_utils
    pkg.speculative = speculative
    sys.modules["mlx_vlm"] = pkg
    sys.modules["mlx_vlm.prompt_utils"] = prompt_utils
    sys.modules["mlx_vlm.speculative"] = speculative

    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    chat_env = SimpleNamespace(
        model_spec=env.model_spec,
        phase=SimpleNamespace(name=lambda: PhaseName.CHAT),
    )

    results = {}

    def stage():
        results["stage"] = provider.run(_call([{"role": "user", "content": "stage work"}]), env)

    def chat():
        _t.sleep(0.08)  # arrive mid-stage
        results["chat"] = provider.run(_call([{"role": "user", "content": "chat turn"}]), chat_env)

    t1 = threading.Thread(target=stage)
    t2 = threading.Thread(target=chat)
    t1.start(); t2.start()
    t1.join(timeout=30); t2.join(timeout=30)

    assert results["stage"].exception is None and results["chat"].exception is None
    assert results["stage"].payload == "S" * 40
    assert results["chat"].payload == "C" * 40
    # once chat started, it ran exclusively: the C block is contiguous
    joined = "".join(order)
    assert "C" * 40 in joined, joined
    # and the stage was genuinely suspended around it (S chunks on both sides)
    c_start = joined.index("C")
    assert "S" in joined[:c_start] and "S" in joined[c_start + 40:], joined


def test_prewarm_loads_model_and_warms_chat_prefix(monkeypatch, tmp_path):
    """Prewarm (#1060) loads the resident model AND runs one CHAT generation
    that warms the shared PromptCacheState — so the FIRST real chat turn
    reuses that exact KV instead of a cold prefill. The warmed state must be
    the SAME object the next real turn's common-prefix trim reads."""
    import engine.mlx_provider as mp

    events = []
    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    sys.modules["mlx_vlm"].load = (
        lambda path: events.append(("load", path)) or ("MODEL", "PROC")
    )
    provider, env = _chat_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit")

    mp.prewarm_chat_prefix(
        "mlx-community/Qwen3.5-9B-4bit",
        [{"role": "system", "content": "PERSONA"}, {"role": "user", "content": ""}],
    )
    # the model was loaded (residency) — the load a cold first turn would pay
    assert any(k == "load" for (k, _p) in events), events
    # warmed as a CHAT generation carrying the prefix cache...
    warm_call = stream.calls[0]
    assert isinstance(warm_call["prompt_cache_state"], _FakePromptCacheState)
    # ...and only ONE token past the prefill (never-worse: a single prefill on
    # the GPU, nothing to monopolize once the preamble KV is stored back).
    assert warm_call["max_tokens"] == 1
    # lease released so the first real turn can take it
    assert mp._owner._chat_prefix_busy is False

    warmed = warm_call["prompt_cache_state"]
    provider.run(_call([{"role": "user", "content": "hi"}]), env)
    # turn 1 is a cache HIT: it reuses the SAME state the prewarm warmed.
    assert stream.calls[1]["prompt_cache_state"] is warmed


def test_prewarm_swallows_missing_model_and_stays_cold(monkeypatch, tmp_path, capsys):
    """A prewarm against a model that isn't downloaded must not raise (it runs
    off a daemon thread in the sidecar). It fails LOUD to stderr — a silently
    dead warm is how the pre-existing eager-warm rotted unnoticed — and the
    first real turn simply pays the cold cost."""
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    monkeypatch.setattr(mp, "mlx_model_dir", lambda mid: tmp_path / "absent" / mid)
    monkeypatch.setattr(mp._owner, "_bundle", None)
    monkeypatch.setattr(mp._owner, "_chat_prefix_busy", False)

    mp.prewarm_chat_prefix(
        "mlx-community/Qwen3.5-9B-4bit", [{"role": "system", "content": "P"}]
    )
    # no crash, and the failure was surfaced (loud), not swallowed
    err = capsys.readouterr().err
    assert "not downloaded" in err or "FileNotFoundError" in err


def test_prewarm_then_real_chat_completes_under_concurrency(monkeypatch, tmp_path):
    """A real chat turn arriving while a prewarm is in flight still completes
    with an intact payload — never worse than cold. Both are chat-priority;
    the prewarm's 1-token lifetime means it cannot starve the real turn."""
    import threading
    import time as _t

    import engine.mlx_provider as mp

    def stream(model, processor, prompt, **kwargs):
        # prewarm prompt has no "real" marker; the real turn does
        n = 1 if "real" not in str(prompt) else 20
        for i in range(n):
            _t.sleep(0.01)
            yield SimpleNamespace(
                text="R" if n == 20 else "P",
                prompt_tokens=1,
                generation_tokens=i + 1,
                finish_reason=None,
            )

    _install_fake_mlx_vlm(monkeypatch, stream)
    pu = sys.modules["mlx_vlm.prompt_utils"]
    pu.apply_chat_template = (
        lambda processor, config, messages, **kw: "real" if "real" in str(messages) else "warm"
    )
    provider, env = _chat_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit")

    results = {}

    def prewarm():
        mp.prewarm_chat_prefix(
            "mlx-community/Qwen3.5-9B-4bit", [{"role": "system", "content": "warm"}]
        )
        results["prewarm"] = True

    def real():
        _t.sleep(0.005)  # arrive just after the prewarm is submitted
        results["real"] = provider.run(
            _call([{"role": "user", "content": "real question"}]), env
        )

    t1 = threading.Thread(target=prewarm)
    t2 = threading.Thread(target=real)
    t1.start(); t2.start()
    t1.join(timeout=30); t2.join(timeout=30)

    assert results.get("prewarm") is True
    assert results["real"].exception is None
    assert results["real"].payload == "R" * 20  # real turn's answer intact


def test_model_switch_unloads_old_before_loading_new(monkeypatch, tmp_path):
    """Tier switches must never co-res two models: the old bundle is
    released (and mlx caches cleared) BEFORE the new load starts."""
    import engine.mlx_provider as mp

    events = []

    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    sys.modules["mlx_vlm"].load = lambda path: events.append(("load", path)) or ("MODEL", "PROC")
    monkeypatch.setattr(mp, "_release_mlx_memory", lambda: events.append(("release",)))

    provider, env_a = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    (tmp_path / "models" / "mlx-community/gemma-4-e4b-it-4bit").mkdir(parents=True)
    env_b = SimpleNamespace(
        model_spec=SimpleNamespace(model=lambda: "mlx-community/gemma-4-e4b-it-4bit"),
        phase=SimpleNamespace(name=lambda: PhaseName.EXTRACTION_LLM),
    )

    r1 = provider.run(_call([{"role": "user", "content": "a"}]), env_a)
    r2 = provider.run(_call([{"role": "user", "content": "b"}]), env_b)
    assert r1.exception is None and r2.exception is None
    kinds = [e[0] for e in events]
    # load A, then release BEFORE load B
    assert kinds == ["load", "release", "load"], events
    assert "Qwen3.5" in events[0][1] and "gemma" in events[2][1]


def test_model_switch_defers_until_active_generation_drains(monkeypatch, tmp_path):
    """A request for a different model must NOT unload under a live
    generation: it waits for the drain, then switches."""
    import threading
    import time as _t

    import engine.mlx_provider as mp

    events = []

    def slow_stream(model, processor, prompt, **kwargs):
        for i in range(25):
            _t.sleep(0.01)
            events.append("chunk")
            yield SimpleNamespace(text="x", prompt_tokens=1, generation_tokens=i + 1, finish_reason=None)

    pkg = ModuleType("mlx_vlm")
    pkg.load = lambda path: events.append(("load", path)) or ("MODEL", "PROC")
    pkg.stream_generate = slow_stream
    prompt_utils = ModuleType("mlx_vlm.prompt_utils")
    prompt_utils.apply_chat_template = lambda processor, config, messages, **kw: "P"
    speculative = ModuleType("mlx_vlm.speculative")
    speculative.load_drafter = lambda path, kind=None, **kw: ("DRAFTER", kind)
    pkg.prompt_utils = prompt_utils
    pkg.speculative = speculative
    sys.modules["mlx_vlm"] = pkg
    sys.modules["mlx_vlm.prompt_utils"] = prompt_utils
    sys.modules["mlx_vlm.speculative"] = speculative

    provider, env_a = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    monkeypatch.setattr(mp, "_release_mlx_memory", lambda: events.append("release"))
    (tmp_path / "models" / "mlx-community/gemma-4-e4b-it-4bit").mkdir(parents=True)
    env_b = SimpleNamespace(
        model_spec=SimpleNamespace(model=lambda: "mlx-community/gemma-4-e4b-it-4bit"),
        phase=SimpleNamespace(name=lambda: PhaseName.EXTRACTION_LLM),
    )

    results = {}

    def a():
        results["a"] = provider.run(_call([{"role": "user", "content": "long"}]), env_a)

    def b():
        _t.sleep(0.06)  # arrive mid-generation on model A
        results["b"] = provider.run(_call([{"role": "user", "content": "switch"}]), env_b)

    t1 = threading.Thread(target=a)
    t2 = threading.Thread(target=b)
    t1.start(); t2.start()
    t1.join(timeout=30); t2.join(timeout=30)

    assert results["a"].exception is None and results["b"].exception is None
    assert results["a"].payload == "x" * 25  # old-model generation intact
    # the release+second load happened only AFTER all of A's chunks
    release_idx = events.index("release")
    assert events[:release_idx].count("chunk") == 25, events


def test_generation_stops_on_cooperative_cancel(monkeypatch, tmp_path):
    """A generation whose should_cancel() returns True is stopped in place by
    the owner: _advance finishes it with ABORTED before pulling another token
    — the hook that lets a hosted-job pause abort a LOCAL generation (which is
    in no scheduler queue and has no HTTP stream, so abort() can't reach it)."""
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_mlx_vlm(monkeypatch, stream)
    _provider_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False)
    mid = "mlx-community/Qwen3.5-9B-4bit"
    stop = {"v": False}
    req = mp._GenRequest(
        call=_call([{"role": "user", "content": "hi"}]), model_id=mid,
        is_chat=False, should_cancel=lambda: stop["v"],
    )
    owner = mp._owner
    owner._start(req)
    assert owner._advance(req) is True   # first token flows (not cancelled)
    stop["v"] = True
    assert owner._advance(req) is False  # cancel observed → generation stopped
    assert req.status == LlmStatus.ABORTED and req.done.is_set()


def _install_fake_with_language_model(monkeypatch, stream):
    """Fake mlx_vlm whose model carries a ``language_model`` holding the
    model-level position state Qwen-style models keep there. A chat call on
    such a model goes through ``_read_chat``; here it passes straight to the
    fake ``stream_generate``."""
    import engine.mlx_provider as mp

    _install_fake_mlx_vlm(monkeypatch, stream)
    lm = SimpleNamespace(_position_ids=None, _rope_deltas=None)
    model = SimpleNamespace(language_model=lm, config={})
    sys.modules["mlx_vlm"].load = lambda path: (model, "PROC")
    monkeypatch.setattr(
        mp, "_read_chat",
        lambda model, processor, messages, prompt, gen_kwargs, reuse:
            sys.modules["mlx_vlm"].stream_generate(model, processor, prompt, **gen_kwargs),
    )
    return lm


def test_stage_prompts_go_to_the_piece_reader_and_text_chat_to_the_chat_reader(
    monkeypatch, tmp_path
):
    """A stage call's prompt, text or photo, goes through the piece reader;
    a text chat turn goes through the chat reader (which also reads in
    pieces) with the saved chat state, and a photo chat reads cold without
    it."""
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_with_language_model(monkeypatch, stream)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    chat_env = SimpleNamespace(
        model_spec=env.model_spec, phase=SimpleNamespace(name=lambda: PhaseName.CHAT)
    )
    read = []

    def reader(model, processor, prompt, gen_kwargs):
        read.append(prompt)
        yield from stream(model, processor, prompt, **gen_kwargs)

    chats = []

    def chat_reader(model, processor, messages, prompt, gen_kwargs, reuse):
        chats.append((messages, reuse))
        yield from stream(model, processor, prompt, **gen_kwargs)

    monkeypatch.setattr(mp, "_read_in_pieces", reader)
    monkeypatch.setattr(mp, "_read_chat", chat_reader)
    b64 = base64.b64encode(b"img").decode()
    photo = [{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}]

    stage = provider.run(_call([{"role": "user", "content": "extract"}]), env)
    chat = provider.run(_call([{"role": "user", "content": "hi"}]), chat_env)
    image = provider.run(_call(photo), env)
    photo_chat = provider.run(_call(photo), chat_env)

    assert [r.payload for r in (stage, chat, image, photo_chat)] == ["hello"] * 4
    assert len(read) == 2, read
    assert len(chats) == 1 and isinstance(chats[0][1], mp._ChatReuse)
    assert chats[0][0] == [{"role": "user", "content": "hi"}]
    assert "prompt_cache_state" not in stream.calls[-1]


def test_chat_cuts_in_between_read_pieces_and_each_keeps_its_position_state(
    monkeypatch, tmp_path
):
    """A chat arriving during a stage call's read runs between two pieces,
    and the model-level position state each request set is back in place
    at every one of its later steps, whatever the other one set meanwhile."""
    import threading
    import time as _t

    import engine.mlx_provider as mp

    order, wrong = [], []
    stage_reading = threading.Event()

    def reader(model, processor, prompt, gen_kwargs):
        lm = model.language_model
        lm._rope_deltas = "stage"
        for _ in range(30):
            stage_reading.set()
            _t.sleep(0.01)
            if lm._rope_deltas != "stage":
                wrong.append(("stage", lm._rope_deltas))
            order.append("P")
            yield mp._PIECE_DONE
        for i in range(3):
            order.append("S")
            yield SimpleNamespace(text="S", prompt_tokens=7000,
                                  generation_tokens=i + 1, finish_reason=None)

    def chat_stream(model, processor, prompt, **kwargs):
        lm = model.language_model
        lm._rope_deltas = "chat"
        for i in range(5):
            if lm._rope_deltas != "chat":
                wrong.append(("chat", lm._rope_deltas))
            order.append("C")
            yield SimpleNamespace(text="C", prompt_tokens=3,
                                  generation_tokens=i + 1, finish_reason=None)

    _install_fake_with_language_model(monkeypatch, chat_stream)
    monkeypatch.setattr(mp, "_read_in_pieces", reader)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    chat_env = SimpleNamespace(
        model_spec=env.model_spec, phase=SimpleNamespace(name=lambda: PhaseName.CHAT)
    )
    results = {}

    def stage():
        results["stage"] = provider.run(_call([{"role": "user", "content": "extract"}]), env)

    t = threading.Thread(target=stage)
    t.start()
    assert stage_reading.wait(10)
    _t.sleep(0.05)
    results["chat"] = provider.run(_call([{"role": "user", "content": "hi"}]), chat_env)
    t.join(timeout=30)

    assert results["stage"].exception is None and results["chat"].exception is None
    assert results["chat"].payload == "CCCCC"
    # Read pieces carry no text: the stage payload is its decode alone, and
    # its prompt size is the one the decode reports.
    assert results["stage"].payload == "SSS"
    assert results["stage"].prompt_tokens == 7000
    joined = "".join(order)
    c = joined.index("C")
    assert "CCCCC" in joined and "P" in joined[:c] and "P" in joined[c + 5:], joined
    assert wrong == []


def _fake_generate_step(lm, cache_offset, seen):
    """Stands in for ``stream_generate`` after a piece read, with the
    behavior of the pinned mlx-vlm that matters here: with a drafter,
    ``generate_step`` clears the model's position state before its first
    step, and Qwen positions each step as its language model does (an
    explicit position wins; no saved delta means recompute from 0; otherwise
    cache offset plus delta)."""

    def start(**kw):
        lm._position_ids = lm._rope_deltas = None
        offset = cache_offset
        for n in (1, 4, 4):  # the final prompt token, then two verify rounds
            explicit = kw.pop("position_ids", None)
            if explicit is not None:
                seen.append(explicit)
            elif lm._rope_deltas is None:
                seen.append(0)
                lm._rope_deltas = 0
            else:
                seen.append(offset + lm._rope_deltas)
            offset += n
            yield SimpleNamespace(text="t", prompt_tokens=7001,
                                  generation_tokens=1, finish_reason=None)

    return start


def test_hand_over_with_a_drafter_places_the_final_token_after_the_read():
    """With a drafter, the final prompt token is read at the cache offset
    (plus the read's delta), not at 0, and later steps position from the
    state the pieces left."""
    import engine.mlx_provider as mp

    lm = SimpleNamespace(_position_ids="pieces", _rope_deltas=0)
    seen = []
    list(mp._hand_over(lm, 7001, object(), _fake_generate_step(lm, 7000, seen)))
    assert seen == [7000, 7001, 7005]

    # A photo's read leaves a nonzero delta; the final token carries it too.
    lm = SimpleNamespace(_position_ids="pieces", _rope_deltas=-300)
    seen = []
    list(mp._hand_over(lm, 7001, object(), _fake_generate_step(lm, 7000, seen)))
    assert seen == [6700, 6701, 6705]


def test_only_the_measured_model_reads_in_pieces(monkeypatch, tmp_path):
    """Every other local model keeps mlx-vlm's one-step read until it is
    measured the same way."""
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_with_language_model(monkeypatch, stream)
    read = []

    def reader(model, processor, prompt, gen_kwargs):
        read.append(prompt)
        yield from stream(model, processor, prompt, **gen_kwargs)

    monkeypatch.setattr(mp, "_read_in_pieces", reader)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/gemma-4-e4b-it-4bit", drafter_present=False
    )
    r = provider.run(_call([{"role": "user", "content": "extract"}]), env)
    assert r.payload == "hello" and read == []
    assert mp._PIECE_READ_MODELS == {"mlx-community/Qwen3.5-9B-4bit"}


def test_a_stopped_read_lets_go_of_its_state_before_the_call_returns(
    monkeypatch, tmp_path
):
    """A read cancelled mid-way is closed on the owner thread before the
    call is reported done, with no later request needed to free it."""
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_with_language_model(monkeypatch, stream)
    _provider_env(monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False)
    events = []

    def reader():
        try:
            while True:
                yield mp._PIECE_DONE
        finally:
            events.append("released")

    stop = {"v": False}
    req = mp._GenRequest(
        call=_call([{"role": "user", "content": "x"}]),
        model_id="mlx-community/Qwen3.5-9B-4bit", is_chat=False,
        should_cancel=lambda: stop["v"],
    )
    req.gen = reader()
    owner = mp._owner
    assert owner._advance(req) is True
    req.done.wait = lambda *a: events.append("done seen") or True
    stop["v"] = True
    assert owner._advance(req) is False
    assert req.status == LlmStatus.ABORTED and req.done.is_set()
    assert events == ["released"] and req.gen is None


def test_a_read_cancelled_while_a_chat_runs_stops_before_the_chat_ends(
    monkeypatch, tmp_path
):
    """Stage calls wait while a chat answers; a pause still reaches them
    then, so a stopped read lets go of its memory without waiting for the
    chat to finish."""
    import threading

    import engine.mlx_provider as mp

    chat_running, chat_may_end = threading.Event(), threading.Event()
    released = threading.Event()
    reading = threading.Event()

    def reader(model, processor, prompt, gen_kwargs):
        try:
            while True:
                reading.set()
                yield mp._PIECE_DONE
        finally:
            released.set()

    def chat_stream(model, processor, prompt, **kwargs):
        # Live until the test lets it end (capped at about 20 s).
        i = 0
        while not chat_may_end.wait(0.005) and i < 4000:
            chat_running.set()
            i += 1
            yield SimpleNamespace(text="", prompt_tokens=3,
                                  generation_tokens=i, finish_reason=None)
        yield SimpleNamespace(text="C", prompt_tokens=3,
                              generation_tokens=i + 1, finish_reason=None)

    _install_fake_with_language_model(monkeypatch, chat_stream)
    monkeypatch.setattr(mp, "_read_in_pieces", reader)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    stop = {"v": False}
    cm = SimpleNamespace(aborted=lambda: stop["v"], is_skipped=lambda c: False)
    stage_env = SimpleNamespace(**vars(env), cancellation_manager=cm)
    chat_env = SimpleNamespace(
        model_spec=env.model_spec, phase=SimpleNamespace(name=lambda: PhaseName.CHAT)
    )
    results = {}
    ts = threading.Thread(target=lambda: results.setdefault(
        "stage", provider.run(_call([{"role": "user", "content": "x"}]), stage_env)))
    ts.start()
    assert reading.wait(10)
    tc = threading.Thread(target=lambda: results.setdefault(
        "chat", provider.run(_call([{"role": "user", "content": "hi"}]), chat_env)))
    tc.start()
    assert chat_running.wait(10)
    stop["v"] = True
    assert released.wait(5), "the read stayed suspended behind the chat"
    ts.join(timeout=5)
    assert tc.is_alive(), "the chat should still be answering"
    assert results["stage"].status == LlmStatus.ABORTED
    chat_may_end.set()
    tc.join(timeout=10)
    assert results["chat"].payload == "C"


def test_a_decoding_call_cancelled_while_a_chat_runs_waits_its_turn_to_close(
    monkeypatch, tmp_path
):
    """Once a stage call is decoding inside mlx-vlm, it holds a process-wide
    wired-limit scope across yields, and the chat's scope is nested inside
    it. A pause during the chat stops the stage call only after the chat's
    scope has closed, so the scopes unwind in order."""
    import threading

    import engine.mlx_provider as mp

    events = []
    decoding, chat_running, chat_may_end = (threading.Event() for _ in range(3))

    def reader(model, processor, prompt, gen_kwargs):
        yield mp._PIECE_DONE
        events.append("stage scope open")
        try:
            i = 0
            while True:
                i += 1
                decoding.set()
                yield SimpleNamespace(text="s", prompt_tokens=9,
                                      generation_tokens=i, finish_reason=None)
        finally:
            events.append("stage scope closed")

    def chat_stream(model, processor, prompt, **kwargs):
        events.append("chat scope open")
        try:
            i = 0
            while not chat_may_end.wait(0.005) and i < 4000:
                chat_running.set()
                i += 1
                yield SimpleNamespace(text="", prompt_tokens=3,
                                      generation_tokens=i, finish_reason=None)
            yield SimpleNamespace(text="C", prompt_tokens=3,
                                  generation_tokens=i + 1, finish_reason=None)
        finally:
            events.append("chat scope closed")

    _install_fake_with_language_model(monkeypatch, chat_stream)
    monkeypatch.setattr(mp, "_read_in_pieces", reader)
    provider, env = _provider_env(
        monkeypatch, tmp_path, "mlx-community/Qwen3.5-9B-4bit", drafter_present=False
    )
    stop = {"v": False}
    cm = SimpleNamespace(aborted=lambda: stop["v"], is_skipped=lambda c: False)
    stage_env = SimpleNamespace(**vars(env), cancellation_manager=cm)
    chat_env = SimpleNamespace(
        model_spec=env.model_spec, phase=SimpleNamespace(name=lambda: PhaseName.CHAT)
    )
    results = {}
    ts = threading.Thread(target=lambda: results.setdefault(
        "stage", provider.run(_call([{"role": "user", "content": "x"}]), stage_env)))
    ts.start()
    assert decoding.wait(10)
    tc = threading.Thread(target=lambda: results.setdefault(
        "chat", provider.run(_call([{"role": "user", "content": "hi"}]), chat_env)))
    tc.start()
    assert chat_running.wait(10)
    stop["v"] = True
    ts.join(timeout=0.5)
    assert "stage scope closed" not in events, events
    chat_may_end.set()
    tc.join(timeout=10)
    ts.join(timeout=10)
    assert events == ["stage scope open", "chat scope open",
                      "chat scope closed", "stage scope closed"], events
    assert results["stage"].status == LlmStatus.ABORTED
    assert results["chat"].payload == "C"


class _FakeAttentionCache:
    """An attention layer's cache: one entry per token, cut back by trim."""

    def __init__(self):
        self.tokens, self.offset = [], 0

    def is_trimmable(self):
        return True

    def trim(self, n):
        self.offset -= n
        self.tokens = self.tokens[: self.offset]

    def read(self, toks):
        self.tokens += toks
        self.offset += len(toks)


class _FakeLinearCache:
    """A linear-attention layer's cache: one running state that cannot be
    cut back. Here the state records every token it has taken in."""

    def __init__(self):
        self.state = [()]

    def is_trimmable(self):
        return False

    def read(self, toks):
        self.state = [self.state[0] + tuple(toks)]


def _fake_chat_call(reuse, ids, points, generated):
    """One chat call the way ``_read_chat`` drives ``_ChatReuse``: take the
    saved cache, read the rest of the prompt (saving the linear state at
    this prompt's restart points), keep it, then decode (the final prompt
    token and the reply go into the same cache). Returns where it restarted
    and the linear state it restarted from."""
    import engine.mlx_provider as mp

    cache, start, kept = reuse.take(ids)
    if cache is None:
        cache = [_FakeAttentionCache(), _FakeLinearCache(), _FakeAttentionCache()]
    restarted_from = cache[1].state[0]
    for c in cache:
        assert len(c.tokens if c.is_trimmable() else c.state[0]) == start
    done = start
    for stop in [p for p in points if p > start] + [len(ids) - 1]:
        for c in cache:
            c.read(ids[done:stop])
        done = stop
        if stop in points:
            kept[stop] = mp._linear_states(cache)
    reuse.keep(ids[:-1], cache, kept, points)
    for c in cache:
        c.read(ids[-1:] + generated)
    return start, restarted_from


def test_a_warm_chat_call_restarts_from_a_saved_point_with_that_points_state():
    """A chat call restarts only where the earlier call saved the linear
    layers' state, and the state it restarts from holds exactly the tokens
    before that point: nothing of the earlier call's own tail or reply."""
    import engine.mlx_provider as mp

    reuse = mp._ChatReuse()
    preamble = list(range(1, 11))
    gen_prompt = [90, 91]
    # Turn 1: preamble, a user message with its notes, the reply prompt.
    t1 = preamble + [50, 51, 52] + gen_prompt
    start, _ = _fake_chat_call(reuse, t1, [10, 13], generated=[7, 8, 9])
    assert start == 0

    # Turn 2 shares only the preamble: restart at its end, from the
    # preamble's own state, not the one after turn 1's notes and reply.
    t2 = preamble + [60, 61] + gen_prompt
    start, state = _fake_chat_call(reuse, t2, [10, 12], generated=[5])
    assert start == 10
    assert state == tuple(preamble)
    assert reuse.token_ids == t2[:-1] and reuse.cache[0].tokens == t2 + [5]

    # The next call appends to turn 2's conversation: restart at its end.
    t3 = preamble + [60, 61] + [70, 71] + [80] + gen_prompt
    start, state = _fake_chat_call(reuse, t3, [10, 15], generated=[4])
    assert start == 12
    assert state == tuple(preamble + [60, 61])

    # Nothing shared: a cold read on a fresh cache.
    start, _ = _fake_chat_call(reuse, [99] + t3, [11], generated=[])
    assert start == 0


def test_a_long_conversation_keeps_only_the_last_prompts_two_points():
    """Turn after turn, only the last prompt's own restart points stay saved,
    each a copy of every linear layer's state; a turn that leaves the
    conversation still restarts at the end of the preamble."""
    import engine.mlx_provider as mp

    reuse = mp._ChatReuse()
    preamble = list(range(1, 11))
    gen_prompt = [90, 91]
    convo = preamble + [50]
    _fake_chat_call(reuse, convo + gen_prompt, [10, len(convo)], generated=[7])
    for turn in range(8):
        convo = convo + [60 + turn, 70 + turn]   # the reply, then the next message
        start, _ = _fake_chat_call(reuse, convo + gen_prompt, [10, len(convo)],
                                   generated=[7])
        assert start == len(convo) - 2
        assert sorted(reuse.points) == [10, len(convo)]

    other = preamble + [55] + gen_prompt
    start, state = _fake_chat_call(reuse, other, [10, 11], generated=[])
    assert start == 10 and state == tuple(preamble)
    assert sorted(reuse.points) == [10, 11]


def test_a_chat_call_gives_up_the_saved_state_while_it_reads():
    """Until a call has read its prompt, the saved state is gone: a call
    stopped mid-read leaves the next one cold, never on a half-read cache."""
    import engine.mlx_provider as mp

    reuse = mp._ChatReuse()
    t1 = list(range(1, 11)) + [50, 90]
    _fake_chat_call(reuse, t1, [10], generated=[7])
    cache, start, _ = reuse.take(list(range(1, 11)) + [60, 90])
    assert cache is not None and start == 10
    assert reuse.take(list(range(1, 11)) + [60, 90]) == (None, 0, {})


def test_restart_points_are_kept_only_where_the_template_renders_a_prefix(monkeypatch):
    """The end of the leading system messages (found without rendering
    them alone, which templates may refuse) and the end of the conversation
    are restart points when they are a prefix of the prompt; one the
    template renders differently is dropped."""
    import engine.mlx_provider as mp

    def render(messages):
        if all(m["role"] == "system" for m in messages):
            raise ValueError("No user query found in messages.")
        out = []
        for m in messages:
            out += [100] + [ord(ch) for ch in m["content"]] + [101]
        return out

    template = {"render": render}
    prompt_utils = ModuleType("mlx_vlm.prompt_utils")
    prompt_utils.apply_chat_template = (
        lambda processor, config, messages, **kw: template["render"](messages))
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", prompt_utils)

    class _Ids(list):
        def tolist(self):
            return list(self)

    def tokenize(rendered):
        return [_Ids(rendered)]

    model = SimpleNamespace(config={})
    msgs = [{"role": "system", "content": "ss"}, {"role": "user", "content": "uu"}]
    ids = render(msgs) + [90, 91]
    # system: [100, s, s, 101], then the user message opens with 100.
    assert mp._restart_points(model, "P", msgs, ids, tokenize) == [5, 8]
    # A template that renders the conversation differently from the prompt.
    template["render"] = lambda m: render(m)[:-1] + [102]
    assert mp._restart_points(model, "P", msgs, ids, tokenize) == [5]
    # No system message: only the end of the conversation.
    template["render"] = render
    one = msgs[1:]
    assert mp._restart_points(model, "P", one, render(one) + [90], tokenize) == [4]


def test_other_models_keep_mlx_vlms_chat_reuse(monkeypatch, tmp_path):
    """Only the measured model gets the exact chat reuse; others keep
    mlx-vlm's ``PromptCacheState`` until they are measured the same way."""
    import engine.mlx_provider as mp

    stream = _FakeStream()
    _install_fake_with_language_model(monkeypatch, stream)
    provider, env = _chat_env(monkeypatch, tmp_path, "mlx-community/gemma-4-e4b-it-4bit")
    provider.run(_call([{"role": "user", "content": "hi"}]), env)
    assert isinstance(stream.kwargs["prompt_cache_state"], _FakePromptCacheState)
    assert not isinstance(mp._owner._bundle[6], mp._ChatReuse)


# ── A photo's vision steps (option A of the photo memory ceiling) ────────────


def _fake_vision_tower(mx, events, limit):
    """A tiny vision tower on real MLX arrays that records each part it runs
    and the MLX cache limit in force when it runs."""

    def part(name, fn):
        def run(*args, **kwargs):
            events.append((name, limit["now"]))
            return fn(*args, **kwargs)
        return run

    return SimpleNamespace(
        patch_embed=part("patch_embed", lambda pv: pv * 2),
        fast_pos_embed_interpolate=part(
            "positions", lambda grid: mx.arange(12, dtype=mx.float32).reshape(4, 3)),
        rot_pos_emb=part("rotary", lambda grid: mx.zeros((4, 2))),
        blocks=[part(f"block{i}", lambda h, cu_seqlens, rotary_pos_emb: h + 1)
                for i in range(3)],
        merger=part("merger", lambda h: h.sum(axis=-1)),
    )


def _install_vision_step_fakes(monkeypatch):
    """Real ``mlx.core`` arrays, with its cache limit recorded rather than
    set, and a stand-in for mlx-vlm's stream and wired-limit helpers."""
    import contextlib

    import pytest
    mx = pytest.importorskip("mlx.core")
    limit = {"now": 1 << 40}

    def set_cache_limit(n):
        previous, limit["now"] = limit["now"], n
        return previous

    monkeypatch.setattr(mx, "set_cache_limit", set_cache_limit)
    common = ModuleType("mlx_vlm.generate.common")
    common.generation_stream = mx.default_stream(mx.default_device())
    common.wired_limit = lambda model, streams=None: contextlib.nullcontext()
    generate = ModuleType("mlx_vlm.generate")
    generate.common = common
    pkg = ModuleType("mlx_vlm")
    pkg.generate = generate
    monkeypatch.setitem(sys.modules, "mlx_vlm", pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", generate)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate.common", common)
    return mx, limit


def test_each_vision_step_runs_under_the_vision_cache_limit_and_restores_it(monkeypatch):
    """Every part of a photo's encoding runs with MLX's cache held to the
    vision limit, and the previous limit is back whenever the encoding
    yields, so a chat cutting in between steps keeps the normal cache."""
    import engine.mlx_provider as mp

    mx, limit = _install_vision_step_fakes(monkeypatch)
    events = []
    model = SimpleNamespace(vision_tower=_fake_vision_tower(mx, events, limit))
    normal = limit["now"]
    steps = mp._encode_image_in_layers(model, mx.ones((4, 3)), mx.array([[1, 2, 2]]))
    at_yields = []
    try:
        while True:
            next(steps)
            at_yields.append(limit["now"])
    except StopIteration:
        pass
    assert {n for n, _ in events} == {
        "patch_embed", "positions", "rotary", "block0", "block1", "block2", "merger"}
    assert all(seen == mp._PHOTO_CACHE_LIMIT_BYTES for _, seen in events), events
    assert at_yields and all(seen == normal for seen in at_yields), at_yields
    assert limit["now"] == normal


def test_a_photos_embedding_and_positions_are_steps_of_their_own(monkeypatch):
    """The patch embedding and the position interpolation each run, and are
    yielded after, before the first layer runs; the features are the same as
    the tower's forward pass in one expression."""
    import engine.mlx_provider as mp

    mx, limit = _install_vision_step_fakes(monkeypatch)
    events = []
    vt = _fake_vision_tower(mx, events, limit)
    pixels, grid = mx.ones((4, 3)), mx.array([[1, 2, 2]])
    steps = mp._encode_image_in_layers(SimpleNamespace(vision_tower=vt), pixels, grid)
    order = []
    try:
        while True:
            next(steps)
            order.append([n for n, _ in events])
            events.clear()
    except StopIteration as done:
        features = done.value
    assert order[:2] == [["patch_embed"], ["positions"]], order
    assert order[2] == ["rotary", "block0"], order

    h = vt.patch_embed(pixels) + vt.fast_pos_embed_interpolate(grid)
    for blk in vt.blocks:
        h = blk(h, cu_seqlens=None, rotary_pos_emb=None)
    assert mx.array_equal(features, vt.merger(h)).item()


def test_a_photos_text_pieces_run_under_the_photo_cache_limit_and_text_reads_do_not(
        monkeypatch):
    """The text pieces read after a photo's encoding run with MLX's cache
    held to the photo limit, and the previous limit is back whenever the read
    yields; a text-only read's pieces keep the normal limit."""
    import engine.mlx_provider as mp

    mx, limit = _install_vision_step_fakes(monkeypatch)
    normal = limit["now"]

    def read(photo):
        seen, at_yields = [], []
        model = SimpleNamespace(language_model=lambda **kw: seen.append(limit["now"]))
        cache = [SimpleNamespace(state=[mx.zeros((1,))])]
        for _ in mp._read_span(model, mx.zeros((1, 5)), mx.zeros((1, 5, 3)), cache, {}, 2,
                               photo=photo):
            at_yields.append(limit["now"])
        return seen, at_yields

    seen, at_yields = read(photo=True)
    assert seen == [mp._PHOTO_CACHE_LIMIT_BYTES] * 2, seen
    assert at_yields == [normal] * 2 and limit["now"] == normal
    seen, at_yields = read(photo=False)
    assert seen == [normal] * 2 and at_yields == [normal] * 2


def test_the_piece_reader_marks_a_photos_text_pieces_and_only_those(monkeypatch):
    """``_read_in_pieces`` asks for the photo limit on the text pieces of a
    read that encoded a photo, and not on a text-only read."""
    import engine.mlx_provider as mp

    mx, _ = _install_vision_step_fakes(monkeypatch)
    vlm = sys.modules["mlx_vlm"]
    vlm.PromptCacheState = lambda: SimpleNamespace(update=lambda ids, cache: None)
    vlm.stream_generate = lambda *a, **k: iter(())
    for name, attrs in {
        "mlx_vlm.generate.ar": {"_chunked_prefill_enabled": lambda *a, **k: True},
        "mlx_vlm.models": {},
        "mlx_vlm.models.cache": {"make_prompt_cache": lambda lm: []},
        "mlx_vlm.speculative": {},
        "mlx_vlm.speculative.utils": {"speculative_prefill_kwargs": lambda *a: {}},
        "mlx_vlm.utils": {"prepare_inputs": lambda *a, **k: dict(inputs)},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(mp, "_READ_PIECE_TOKENS", 2)
    monkeypatch.setattr(mp, "_PHOTO_READ_PIECE_TOKENS", 2)

    def encode(model, pixel_values, grid_thw):
        yield mp._PIECE_DONE
        return mx.zeros((2, 3))

    marked = []

    def read_span(*args, photo=False, **kwargs):
        marked.append(photo)
        yield mp._PIECE_DONE

    monkeypatch.setattr(mp, "_encode_image_in_layers", encode)
    monkeypatch.setattr(mp, "_read_span", read_span)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5", image_token_index=None),
        vision_tower=SimpleNamespace(patch_embed=SimpleNamespace(
            proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.bfloat16)))),
        language_model=SimpleNamespace(),
        get_input_embeddings=lambda *a, **k: SimpleNamespace(
            inputs_embeds=mx.zeros((1, 5, 3)), to_dict=lambda: {}),
    )
    inputs = {"input_ids": mx.zeros((1, 5)), "pixel_values": mx.ones((4, 3)),
              "image_grid_thw": mx.array([[1, 2, 2]])}
    list(mp._read_in_pieces(model, "PROC", "P", {"image": ["photo.png"]}))
    inputs = {"input_ids": mx.zeros((1, 5))}
    list(mp._read_in_pieces(model, "PROC", "P", {"image": None}))
    assert marked == [True, False]
