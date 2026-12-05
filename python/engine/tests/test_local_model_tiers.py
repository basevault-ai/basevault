"""RAM-tier local model selection (``engine.models.LOCAL_MODEL_TIERS``).

The auto-pick takes the highest tier the machine's RAM allows; the
catalog gates the Settings selector the same way (enabled flags). The
human's table: <16GB → e4b, 16 → qwen3.5-9b, 24 → gemma-26b-a4b,
32+ → qwen3.6-35b-a3b; on 16GB exactly the first two tiers are
selectable.
"""
import engine.models as models


def _with_ram(monkeypatch, gb):
    monkeypatch.setattr(models, "_machine_ram_gb_cache", gb)


def test_tier_pick_matches_ram_table(monkeypatch):
    for gb, expected in [
        (8, "mlx-community/gemma-4-e4b-it-4bit"),
        (16, "mlx-community/Qwen3.5-9B-4bit"),
        (24, "mlx-community/gemma-4-26b-a4b-it-4bit"),
        (32, "mlx-community/Qwen3.6-35B-A3B-4bit"),
        (64, "mlx-community/Qwen3.6-35B-A3B-4bit"),
    ]:
        _with_ram(monkeypatch, gb)
        assert models.default_local_mlx_model() == expected, gb


def test_catalog_enables_exactly_the_tiers_that_fit(monkeypatch):
    _with_ram(monkeypatch, 16)
    cat = models.local_model_catalog()
    enabled = [m["id"] for m in cat["models"] if m["enabled"]]
    assert enabled == [
        "mlx-community/gemma-4-e4b-it-4bit",
        "mlx-community/Qwen3.5-9B-4bit",
    ]
    _with_ram(monkeypatch, 32)
    cat = models.local_model_catalog()
    assert all(m["enabled"] for m in cat["models"])


def test_every_tier_has_a_drafter_pairing():
    for t in models.LOCAL_MODEL_TIERS:
        pairing = models.drafter_for_model(t["id"])
        assert pairing == (t["drafter"], t["draft_block"])


def test_stage_lane_shared_chat_lane_separate(monkeypatch):
    """The LOCAL two-lane design (#1070): every NON-chat Mode.LOCAL
    ModelSpec — stage, vision, embeddings — shares ONE ThrottledScheduler
    (pool=1), so a stage call never fans out. CHAT rides its OWN pool=1
    lane so it reaches the generation owner without queuing behind an
    in-flight stage at the scheduler (the ~17s freeze). GPU work stays
    serialized at the owner, which preempts for chat — the second lane is
    dispatch-only, NOT a second concurrent generation."""
    from kernel.enums import PhaseName

    _with_ram(monkeypatch, 16)
    monkeypatch.setattr(models, "_SPEC_CACHE", {})
    monkeypatch.setattr(models, "_LOCAL_SCHEDULER", None)
    monkeypatch.setattr(models, "_LOCAL_CHAT_SCHEDULER", None)
    chat = models.chat_spec_for_mode(models.Mode.LOCAL)
    stage = models.spec_for_stage(PhaseName.EXTRACTION_LLM, models.Mode.LOCAL)
    vision = models.vision_spec_for_mode(models.Mode.LOCAL)
    embed = models.embedding_spec_for_mode(models.Mode.LOCAL)
    assert chat is not stage  # distinct identities...
    sched = stage.scheduler()
    assert vision.scheduler() is sched  # ...non-chat all share the one lane
    assert embed.scheduler() is sched
    assert chat.scheduler() is not sched  # ...chat has its OWN lane
    assert sched.pool._max_workers == 1  # each lane is pool=1
    assert chat.scheduler().pool._max_workers == 1
    # TEE specs are untouched by the local invariant: distinct schedulers
    tee_a = models._tee_spec_for_model("kimi-k2-6")
    tee_b = models._tee_spec_for_model("gpt-oss-120b")
    assert tee_a.scheduler() is not tee_b.scheduler()
    assert tee_a.scheduler() is not sched


def test_one_scheduler_one_router_correct_backends(monkeypatch):
    """The shared local scheduler dispatches through its anchor spec's
    provider (kernel behavior), so all local specs must carry the ONE
    router — and the router must send embeddings to Ollama and text to
    the configured backend. Regression: embeddings calls executed on
    MlxProvider and failed 9×/run hunting a nonexistent nomic MLX
    snapshot (job my4n)."""
    from kernel.enums import PhaseName
    from engine.mlx_provider import MlxProvider

    _with_ram(monkeypatch, 16)
    monkeypatch.setattr(models, "_SPEC_CACHE", {})
    monkeypatch.setattr(models, "_LOCAL_SCHEDULER", None)
    monkeypatch.setattr(models, "_LOCAL_CHAT_SCHEDULER", None)
    monkeypatch.setattr(models, "_LOCAL_ROUTER", None)
    monkeypatch.setattr(models, "_read_config", lambda: {"local_backend": "mlx"})

    chat = models.chat_spec_for_mode(models.Mode.LOCAL)
    stage = models.spec_for_stage(PhaseName.EXTRACTION_LLM, models.Mode.LOCAL)
    embed = models.embedding_spec_for_mode(models.Mode.LOCAL)
    router = chat.inference_provider()
    assert isinstance(router, models.LocalRouterProvider)
    assert stage.inference_provider() is router
    assert embed.inference_provider() is router
    # routing: embeddings -> in-process llama.cpp (#519); text -> mlx
    from engine.llamacpp_embed_provider import LlamaCppEmbedProvider
    assert isinstance(router.backend_for_model("nomic-embed-text"), LlamaCppEmbedProvider)
    assert isinstance(router.backend_for_model(stage.model()), MlxProvider)
    # and the two-lane invariant still holds: non-chat share the router AND
    # one scheduler; chat shares the router but rides its own lane (#1070)
    assert stage.scheduler() is embed.scheduler()
    assert chat.scheduler() is not stage.scheduler()


def _reset_lanes(monkeypatch):
    monkeypatch.setattr(models, "_SPEC_CACHE", {})
    monkeypatch.setattr(models, "_LOCAL_SCHEDULER", None)
    monkeypatch.setattr(models, "_LOCAL_CHAT_SCHEDULER", None)
    monkeypatch.setattr(models, "_LOCAL_ROUTER", None)
    monkeypatch.setattr(models, "_read_config", lambda: {"local_backend": "mlx"})


def test_chat_turn_embeddings_ride_the_chat_lane(monkeypatch):
    """A chat turn's embeddings take the chat lane, not the shared lane
    where they queued behind stage calls; pipeline embeddings stay on the
    shared lane. No local lane spaces its dispatches, so an embed never
    holds the turn's next chat call."""
    from kernel.enums import PhaseName

    _with_ram(monkeypatch, 16)
    _reset_lanes(monkeypatch)
    # Built before chat's own spec, as build_env does.
    chat_embed = models.embedding_spec_for_mode(models.Mode.LOCAL, chat=True)
    embed = models.embedding_spec_for_mode(models.Mode.LOCAL)
    chat = models.chat_spec_for_mode(models.Mode.LOCAL)
    stage = models.spec_for_stage(PhaseName.EXTRACTION_LLM, models.Mode.LOCAL)

    assert chat_embed.scheduler() is chat.scheduler()
    assert embed.scheduler() is stage.scheduler()
    assert chat.scheduler() is not stage.scheduler()
    for spec in (chat_embed, embed, chat, stage,
                 models.vision_spec_for_mode(models.Mode.LOCAL)):
        assert spec.scheduler().seconds_between_requests == 0.0
        assert spec.scheduler().pool._max_workers == 1
    # Same model and the one router: only the lane differs.
    assert chat_embed.model() == embed.model()
    assert chat_embed.inference_provider() is embed.inference_provider()


def test_chat_flag_changes_nothing_off_local(monkeypatch):
    _reset_lanes(monkeypatch)
    assert (models.embedding_spec_for_mode(models.Mode.TEE, chat=True)
            is models.embedding_spec_for_mode(models.Mode.TEE))


def test_chat_env_embeds_on_the_chat_lane(monkeypatch):
    """The host's chat env registers the chat-lane embed spec for
    EMBEDDINGS; a pipeline env (no flag) keeps the shared lane."""
    from kernel.enums import PhaseName

    import engine.host as host
    from engine.env import build_env

    _with_ram(monkeypatch, 16)
    _reset_lanes(monkeypatch)

    def embed_lane(env):
        return env._execution_specs[PhaseName.EMBEDDINGS][0].scheduler()

    chat_env = host._build_chat_env(models.Mode.LOCAL)
    pipeline_env = build_env(models.Mode.LOCAL, caching=False)
    assert embed_lane(chat_env) is models._LOCAL_CHAT_SCHEDULER
    assert embed_lane(pipeline_env) is models._LOCAL_SCHEDULER
    assert models._LOCAL_CHAT_SCHEDULER is not models._LOCAL_SCHEDULER


def test_cold_concurrent_builds_share_one_chat_lane(monkeypatch):
    """A chat turn's env (chat embed spec) and a pipeline env (chat text
    spec) built at the same moment on a cold process end on ONE chat lane:
    lane choice, creation and publication are one atomic step."""
    import threading
    import time

    _with_ram(monkeypatch, 16)
    _reset_lanes(monkeypatch)
    real_spec = models.PipelineModelSpec

    def slow_spec(*args, **kwargs):
        time.sleep(0.05)  # widen the window between choosing and publishing
        return real_spec(*args, **kwargs)

    monkeypatch.setattr(models, "PipelineModelSpec", slow_spec)
    gate = threading.Barrier(2)
    built = {}

    def build(name, fn):
        gate.wait(5)
        built[name] = fn()

    threads = [
        threading.Thread(target=build, args=("text", models._local_chat_spec)),
        threading.Thread(target=build, args=(
            "embed", lambda: models.embedding_spec_for_mode(models.Mode.LOCAL, chat=True))),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    lane = models._LOCAL_CHAT_SCHEDULER
    assert lane is not None
    assert built["text"].scheduler() is lane
    assert built["embed"].scheduler() is lane
    assert all(s.scheduler() is lane for k, s in models._SPEC_CACHE.items()
               if k.startswith(("local-chat::", "embed-chat::")))


def test_cold_concurrent_first_embeds_share_one_provider(monkeypatch):
    """The first embeds from both lanes on a cold process reach ONE
    llama.cpp provider (one native context behind one lock), not one each."""
    import threading
    import time

    import engine.llamacpp_embed_provider as lep

    _reset_lanes(monkeypatch)

    class SlowProvider:
        def __init__(self):
            time.sleep(0.05)  # widen the check-then-create window

    monkeypatch.setattr(lep, "LlamaCppEmbedProvider", SlowProvider)
    gate = threading.Barrier(4)
    got = []

    def first_embed():
        gate.wait(5)
        got.append(models._local_router().backend_for_model(models.LOCAL_EMBED_MODEL_ID))

    threads = [threading.Thread(target=first_embed) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(got) == 4 and len({id(p) for p in got}) == 1
