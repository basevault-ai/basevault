"""Regression tests for ``engine.llamacpp_embed_provider`` (#519).

Invariants pinned:
  1. The kernel embed-batch contract: N user messages in → ONE
     LlmResponse with payload list[list[float]], vector[i] per
     message[i] — the exact shape the Ollama/Tinfoil branches serve.
  2. normalize=True on the llama.cpp call (same L2-normalized v1.5
     space as the previous routes — zero re-embed).
  3. Missing GGUF fails loudly with the in-app remedy.
  4. Injected errors surface without touching llama.
"""
import sys
from types import ModuleType, SimpleNamespace

from kernel.abstractions import LlmCall, LlmStatus
from kernel.enums import PhaseName

from engine.models import EMBED_GGUF_FILE, EMBED_GGUF_REPO


def _env():
    from engine.models import LOCAL_EMBED_MODEL_ID
    return SimpleNamespace(
        model_spec=SimpleNamespace(model=lambda: LOCAL_EMBED_MODEL_ID),
        phase=SimpleNamespace(name=lambda: PhaseName.EMBEDDINGS),
    )


def _call(texts):
    return LlmCall(
        id="e1",
        messages=[{"role": "user", "content": t} for t in texts],
        max_tokens=0,
        previous_call_id="",
        context=None,
        stream_handler=None,
    )


def _fake_llama(monkeypatch, tmp_path, recorded):
    (tmp_path / "models" / EMBED_GGUF_REPO).mkdir(parents=True)
    (tmp_path / "models" / EMBED_GGUF_REPO / EMBED_GGUF_FILE).write_bytes(b"gguf")

    class FakeLlama:
        def __init__(self, **kwargs):
            recorded["init"] = kwargs

        def tokenize(self, data: bytes):
            # One token per character, like a dense script.
            return list(data.decode("utf-8"))

        def embed(self, inputs, **kwargs):
            recorded["embed"] = {"inputs": inputs, **kwargs}
            recorded.setdefault("embedded", []).extend(inputs)
            return [[float(i), 0.5] for i in range(len(inputs))]

    mod = ModuleType("llama_cpp")
    mod.Llama = FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)

    import engine.llamacpp_embed_provider as lep
    monkeypatch.setattr(lep, "mlx_model_dir", lambda rid: tmp_path / "models" / rid)
    return lep.LlamaCppEmbedProvider()


def test_batch_contract_and_normalized_space(monkeypatch, tmp_path):
    recorded = {}
    provider = _fake_llama(monkeypatch, tmp_path, recorded)
    resp = provider.run(_call(["search_document: a", "search_query: b"]), _env())
    assert resp.exception is None
    assert resp.payload == [[0.0, 0.5], [1.0, 0.5]]
    # caller's task prefixes pass through untouched
    assert recorded["embed"]["inputs"] == ["search_document: a", "search_query: b"]
    # same L2-normalized space as the ollama/tinfoil routes
    assert recorded["embed"]["normalize"] is True
    # never cut silently: an over-window input is rejected before embed
    assert recorded["embed"]["truncate"] is False
    # embedding-mode Metal load; context = the one LOCAL window constant
    from engine.models import EMBED_LOCAL_CONTEXT
    assert recorded["init"]["embedding"] is True
    assert recorded["init"]["n_ctx"] == EMBED_LOCAL_CONTEXT
    assert recorded["init"]["n_ubatch"] == EMBED_LOCAL_CONTEXT
    assert recorded["init"]["n_gpu_layers"] == -1


def test_missing_gguf_fails_loud_with_remedy(monkeypatch, tmp_path):
    import engine.llamacpp_embed_provider as lep
    monkeypatch.setattr(lep, "mlx_model_dir", lambda rid: tmp_path / "nope" / rid)
    provider = lep.LlamaCppEmbedProvider()
    try:
        provider.run(_call(["x"]), _env())
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError as e:
        assert "Settings" in str(e) and EMBED_GGUF_FILE in str(e)


def test_injected_errors_surface_without_llama(monkeypatch, tmp_path):
    recorded = {}
    provider = _fake_llama(monkeypatch, tmp_path, recorded)
    provider.inject_errors(PhaseName.EMBEDDINGS, [LlmStatus.OTHER])
    resp = provider.run(_call(["x"]), _env())
    assert resp.status == LlmStatus.OTHER
    assert "embed" not in recorded  # llama never touched


def test_local_embed_spec_carries_honest_v15_identity(monkeypatch):
    """The LOCAL embed spec records the upstream HF id, not the ollama
    tag alias — llm-calls and run-config snapshots show what actually
    served. The router treats BOTH ids as the embed route (TEE keeps
    the wire alias)."""
    import engine.models as models

    monkeypatch.setattr(models, "_SPEC_CACHE", {})
    monkeypatch.setattr(models, "_LOCAL_SCHEDULER", None)
    monkeypatch.setattr(models, "_LOCAL_ROUTER", None)
    monkeypatch.setattr(models, "_read_config", lambda: {"local_backend": "mlx"})
    spec = models.embedding_spec_for_mode(models.Mode.LOCAL)
    assert spec.model() == "nomic-ai/nomic-embed-text-v1.5@ctx8192"
    router = spec.inference_provider()
    from engine.llamacpp_embed_provider import LlamaCppEmbedProvider
    assert isinstance(router.backend_for_model(spec.model()), LlamaCppEmbedProvider)
    assert isinstance(router.backend_for_model("nomic-embed-text"), LlamaCppEmbedProvider)


def test_input_over_the_token_window_is_a_sizing_error(monkeypatch, tmp_path):
    """An input over the window, counted with the model's tokenizer, comes
    back as the standard context-length error and never reaches embed."""
    from engine.models import EMBED_LOCAL_CONTEXT
    recorded = {}
    provider = _fake_llama(monkeypatch, tmp_path, recorded)
    resp = provider.run(_call(["ok", "語" * (EMBED_LOCAL_CONTEXT + 1)]), _env())
    assert resp.payload is None
    assert "maximum context length" in str(resp.exception)
    assert "embed" not in recorded


def test_local_record_under_the_char_budget_but_over_the_window_is_trimmed(
        monkeypatch, tmp_path):
    """The stage's character budget (3 chars/token) passes a dense-script
    record that is over LOCAL's token window. The provider rejects it as
    sizing, the stage shrinks it until it fits and logs the trim; no
    over-window input ever reaches llama.cpp."""
    from kernel.execution_env import ExecutionEnv
    from engine.jobs.pipeline_job import PipelineJob
    from engine.models import EMBED_LOCAL_CONTEXT, LOCAL_EMBED_MODEL_ID, PipelineModelSpec
    from engine.rag_vector_store import StoredRecord

    recorded = {}
    provider = _fake_llama(monkeypatch, tmp_path, recorded)
    monkeypatch.setattr("engine.phases.embeddings._assert_unit_norm", lambda v: None)
    spec = PipelineModelSpec(provider, LOCAL_EMBED_MODEL_ID, EMBED_LOCAL_CONTEXT,
                             max_parallelism=1)
    env = ExecutionEnv()
    env.register_spec(PhaseName.EMBEDDINGS, spec, spec, thinking=False)
    text = "\n".join("語" * 99 for _ in range(100))  # 9,999 chars < 24,576
    job = PipelineJob({"embed_records": [StoredRecord(kind="document",
                                                      record_id="d", text=text)]},
                      only=(PhaseName.EMBEDDINGS,))
    out = job.run(job.initial_input(), env).data

    assert [r.record_id for r, _ in out["pairs"]] == ["d"]
    assert max(len(t) for t in recorded["embedded"]) <= EMBED_LOCAL_CONTEXT
    [trim] = out["embed_trimmed"]
    assert trim["chars"] == len(text) and trim["sent_chars"] <= EMBED_LOCAL_CONTEXT
    assert out["embed_not_embedded"] == []


def test_window_change_never_serves_a_cached_legacy_vector(monkeypatch, tmp_path):
    """A call cached under the pre-window LOCAL identity (a 2048-window
    vector of a long input) is not served after the window changed: the
    provider runs. Control: the same cache entry IS served to a spec still
    carrying the legacy identity."""
    from kernel.abstractions import CachingHook, LlmResponse
    from kernel.execution_env import ExecutionEnv
    from engine.jobs.pipeline_job import PipelineJob
    from engine.models import EMBED_LOCAL_CONTEXT, LOCAL_EMBED_MODEL_ID, PipelineModelSpec
    from engine.rag_vector_store import StoredRecord

    legacy_id = "nomic-ai/nomic-embed-text-v1.5"

    class _LegacyCache(CachingHook):
        def save(self, key, call, response):
            pass

        def has(self, key):
            return f"::{legacy_id}::" in key

        def load(self, key):
            if not self.has(key):
                return None
            return None, LlmResponse(LlmStatus.OK, [[0.0, 1.0]], None, 0, 0, 0, 0, None, 0.0)

    def run(model_id):
        recorded = {}
        provider = _fake_llama(monkeypatch, tmp_path / model_id.replace("/", "_"), recorded)
        monkeypatch.setattr("engine.phases.embeddings._assert_unit_norm", lambda v: None)
        spec = PipelineModelSpec(provider, model_id, EMBED_LOCAL_CONTEXT, max_parallelism=1)
        env = ExecutionEnv()
        env.register_spec(PhaseName.EMBEDDINGS, spec, spec, thinking=False)
        env.register_caching_hook(_LegacyCache())
        job = PipelineJob({"embed_records": [StoredRecord(kind="document", record_id="d",
                                                          text="a long legacy input")]},
                          only=(PhaseName.EMBEDDINGS,))
        out = job.run(job.initial_input(), env).data
        return recorded, out

    recorded, out = run(LOCAL_EMBED_MODEL_ID)
    assert recorded["embedded"] == ["a long legacy input"]
    assert out["pairs"][0][1] != [0.0, 1.0]

    recorded, out = run(legacy_id)
    assert "embedded" not in recorded
    assert out["pairs"][0][1] == [0.0, 1.0]


def test_calls_from_two_lanes_take_turns_on_the_one_context(monkeypatch, tmp_path):
    """Pipeline and chat-turn embeddings reach the same llama.cpp context
    from two lanes; calls into it must never overlap."""
    import threading
    import time

    recorded = {}
    provider = _fake_llama(monkeypatch, tmp_path, recorded)
    llama = provider._get_llama()
    inside = {"now": 0, "max": 0}
    guard = threading.Lock()
    real_embed = llama.embed

    def slow_embed(inputs, **kwargs):
        with guard:
            inside["now"] += 1
            inside["max"] = max(inside["max"], inside["now"])
        time.sleep(0.05)
        with guard:
            inside["now"] -= 1
        return real_embed(inputs, **kwargs)

    llama.embed = slow_embed
    threads = [threading.Thread(target=provider.run, args=(_call([f"t{i}"]), _env()))
               for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(recorded["embedded"]) == 4
    assert inside["max"] == 1


def test_a_call_stopped_while_waiting_for_the_context_never_runs(monkeypatch, tmp_path):
    """A call queued behind another lane's batch whose run is stopped in
    the meantime returns ABORTED without reaching the native context."""
    import threading

    from kernel.abstractions import LlmStatus

    recorded = {}
    provider = _fake_llama(monkeypatch, tmp_path, recorded)
    llama = provider._get_llama()
    real_embed = llama.embed
    in_first, release = threading.Event(), threading.Event()

    def held_embed(inputs, **kwargs):
        in_first.set()
        release.wait(10)
        return real_embed(inputs, **kwargs)

    llama.embed = held_embed
    stopped = {"v": False}
    cm = SimpleNamespace(aborted=lambda: stopped["v"], is_skipped=lambda call: False)
    waiting_env = _env()
    waiting_env.cancellation_manager = cm
    first = threading.Thread(target=provider.run, args=(_call(["batch"]), _env()))
    first.start()
    assert in_first.wait(10)
    out = {}
    second = threading.Thread(
        target=lambda: out.setdefault("r", provider.run(_call(["lookup"]), waiting_env)))
    second.start()
    stopped["v"] = True
    release.set()
    first.join(10)
    second.join(10)
    assert out["r"].status == LlmStatus.ABORTED
    assert recorded["embedded"] == ["batch"]


def test_the_embedder_loads_with_flash_attention_over_the_full_window(
    monkeypatch, tmp_path
):
    """Flash attention keeps llama.cpp's attention working memory small
    (0.47 GB instead of 3.5 GB at the 8,192-token window), so the embedder
    and a photo read fit on a 16 GB Mac's GPU together. The window itself
    is unchanged."""
    from engine.models import EMBED_LOCAL_CONTEXT

    recorded = {}
    provider = _fake_llama(monkeypatch, tmp_path, recorded)
    provider._get_llama()
    init = recorded["init"]
    assert init["flash_attn"] is True
    assert init["n_ctx"] == init["n_batch"] == init["n_ubatch"] == EMBED_LOCAL_CONTEXT
