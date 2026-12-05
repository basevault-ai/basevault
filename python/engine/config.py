"""The one reader for ~/.basevault/config.json — app preferences.

config.json is the single source of truth for app preferences: mode,
subject, stage_models, chatbot, local_backend / local model ids,
obsidian_*, dev toggles. Written by the wizard / Settings; read
directly by the pipeline (not bridged through env vars). Every module
that needs a preference reads through this function so test hermeticity
has a single choke point to patch.

Importing this module also loads the app .env (idempotent), so
preference readers and API-key consumers see one consistent
environment regardless of import order.
"""
from __future__ import annotations

from pathlib import Path

from engine._dotenv import load as _load_dotenv
_load_dotenv()


def _read_app_config() -> dict:
    """Read ~/.basevault/config.json. Returns {} on any error.

    config.json is the single source of truth for app preferences:
    subject, tee_provider, tee_model, test_model, local_model,
    obsidian_*, local_setup_mode. Written by the wizard / Settings;
    read directly by the pipeline (not bridged through env vars).
    """
    p = Path.home() / ".basevault" / "config.json"
    if not p.exists():
        return {}
    try:
        import json as _json
        data = _json.loads(p.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}
