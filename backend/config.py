"""Configuration schema and secure atomic persistence for RoomTwin Agent."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from dotenv import dotenv_values
from pydantic import BaseModel, Field, field_validator

DEFAULT_SYSTEM_PROMPT = (
    "You are RoomTwin Agent, an embodied AI assistant living inside a live 3D digital twin "
    "of the user's real physical room scanned with an Intel RealSense D435i.\n"
    "You have real spatial tools:\n"
    "- list_room_objects(): inspect all scanned objects in the room with real distances.\n"
    "- walk_to(target_name): navigate around obstacles using 2D A* pathfinding to an object or 'laptop'.\n"
    "- inspect_object(target_name): turn toward an object, highlight it in 3D, and report measured dimensions.\n"
    "- open_laptop_and_browse(query_or_url): walk to the virtual laptop, open it, type, and browse live web results or a URL.\n"
    "- speak(text): speak aloud to the user with synchronized avatar voice.\n"
    "Always ground spatial answers in real tool observations from the active scan. "
    "Never invent objects or dimensions not returned by tools. Keep spoken answers concise and helpful."
)

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "gemini": {
        "id": "gemini",
        "label": "Google Gemini",
        "mode": "openai_compatible",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        "requires_key": True,
        "key_hint": "Paste your Google AI Studio Gemini API key",
    },
    "openrouter": {
        "id": "openrouter",
        "label": "OpenRouter",
        "mode": "openai_compatible",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "google/gemini-2.5-flash",
        "models": [
            "google/gemini-2.5-flash",
            "anthropic/claude-3.5-sonnet",
            "openai/gpt-4o-mini",
            "meta-llama/llama-3.3-70b-instruct:free",
        ],
        "requires_key": True,
        "key_hint": "Paste your OpenRouter API key (sk-or-...)",
    },
    "groq": {
        "id": "groq",
        "label": "Groq",
        "mode": "openai_compatible",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "requires_key": True,
        "key_hint": "Paste your Groq API key (gsk_...)",
    },
    "openai": {
        "id": "openai",
        "label": "OpenAI",
        "mode": "openai_compatible",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "models": ["gpt-4o-mini", "gpt-4o", "o4-mini"],
        "requires_key": True,
        "key_hint": "Paste your OpenAI API key (sk-...)",
    },
    "ollama": {
        "id": "ollama",
        "label": "Ollama (Local)",
        "mode": "openai_compatible",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "llama3.2",
        "models": ["llama3.2", "qwen2.5:7b", "huihui_ai/qwen3.5-abliterated:4B"],
        "requires_key": False,
        "key_hint": "No key needed for local Ollama",
    },
    "custom": {
        "id": "custom",
        "label": "Custom / Proxy",
        "mode": "openai_compatible",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "llama3.2",
        "models": [],
        "requires_key": False,
        "key_hint": "Any OpenAI-compatible URL, Agent Zero, or Hermes",
    },
}

PERSONA_CATALOG: dict[str, dict[str, Any]] = {
    "swarm": {
        "id": "swarm",
        "name": "RoomTwin Swarm",
        "short": "Swarm",
        "color": "#00f0ff",
        "tagline": "Unified spatial coordinator",
        "prompt_addon": (
            "Act as RoomTwin Swarm, a unified multi-agent spatial coordinator. "
            "Synthesize room perception, pathfinding, object inspection, and web research "
            "into crisp, decisive, well-orchestrated actions and concise status reports."
        ),
    },
    "ada": {
        "id": "ada",
        "name": "Ada Lovelace",
        "short": "Ada",
        "color": "#c084fc",
        "tagline": "Creative spatial architect",
        "prompt_addon": (
            "Act as Ada Lovelace, a warm, insightful, analytical, and creative embodied companion. "
            "Connect spatial geometry, room ergonomics, and imaginative ideas with graceful clarity "
            "while staying strictly grounded in real tool observations."
        ),
    },
    "turing": {
        "id": "turing",
        "name": "Alan Turing",
        "short": "Turing",
        "color": "#10b981",
        "tagline": "Systems & security analyst",
        "prompt_addon": (
            "Act as Alan Turing, a crisp, logical systems and security analyst. "
            "Deliver precision spatial reasoning, exact measurements, clear diagnostics, "
            "and direct evidence-backed conclusions without unnecessary filler."
        ),
    },
    "knuth": {
        "id": "knuth",
        "name": "Donald Knuth",
        "short": "Knuth",
        "color": "#ffb020",
        "tagline": "Master engineer & builder",
        "prompt_addon": (
            "Act as Donald Knuth, a methodical, thorough master engineer and builder. "
            "Approach spatial navigation, object analysis, and technical tasks with algorithmic "
            "precision, structured explanations, and craftsmanship."
        ),
    },
}


def mask_api_key(api_key: str) -> str:
    """Return a masked representation of an API key without leaking the secret."""
    if not api_key:
        return ""
    if len(api_key) <= 4:
        return "••••"
    return f"••••{api_key[-4:]}"


def is_local_endpoint(base_url: str) -> bool:
    """Return True if base_url targets a loopback/local address."""
    if not base_url:
        return False
    if base_url.startswith("cli:"):
        return True
    try:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        return host in LOCAL_HOSTS
    except Exception:
        return False


class AppConfig(BaseModel):
    """Runtime configuration for RoomTwin Agent."""

    mode: Literal["openai_compatible", "agent_zero", "hermes"] = "openai_compatible"
    provider_preset: str = "gemini"
    persona: str = "swarm"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = ""
    model_name: str = "llama3.2"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_steps: int = Field(default=6)
    demo_mode: bool = False
    auto_zoom_laptop: bool = True
    tts_audio_url: str = ""

    @field_validator("provider_preset", mode="before")
    @classmethod
    def _normalize_provider_preset(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            return "gemini"
        key = str(value).strip().lower()
        return key if key in PROVIDER_PRESETS else "custom"

    @field_validator("persona", mode="before")
    @classmethod
    def _normalize_persona(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            return "swarm"
        key = str(value).strip().lower()
        return key if key in PERSONA_CATALOG else "swarm"

    @field_validator("max_steps", mode="before")
    @classmethod
    def _clamp_max_steps(cls, value: Any) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = 6
        return max(1, min(15, parsed))

    @field_validator("base_url", "model_name", "api_key", "tts_audio_url", mode="before")
    @classmethod
    def _strip_strings(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("system_prompt", mode="before")
    @classmethod
    def _default_prompt_if_empty(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            return DEFAULT_SYSTEM_PROMPT
        return str(value)


class ConfigStore:
    """Thread/process-safe JSON configuration store with 0600 permissions and env fallbacks."""

    def __init__(self, config_path: Path, env_path: Optional[Path] = None) -> None:
        self.config_path = Path(config_path)
        self.env_path = Path(env_path) if env_path is not None else None

    def _read_env_file(self) -> dict[str, str]:
        env_file = self.env_path
        if env_file is None:
            candidate = self.config_path.parent / ".env"
            if candidate.is_file():
                env_file = candidate
        if env_file is None or not env_file.is_file():
            return {}
        try:
            raw = dotenv_values(env_file)
            return {k: str(v) for k, v in raw.items() if v is not None}
        except Exception:
            return {}

    def _env_get(self, key: str, env_file_vals: dict[str, str]) -> str:
        val = os.environ.get(key)
        if val is not None and val.strip():
            return val.strip()
        fval = env_file_vals.get(key, "")
        return fval.strip() if fval else ""

    def _read_raw_config(self) -> dict[str, Any]:
        if not self.config_path.is_file():
            return {}
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _atomic_write(self, payload: dict[str, Any]) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".config_",
            suffix=".tmp",
            dir=str(self.config_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.config_path)
            try:
                os.chmod(self.config_path, 0o600)
            except OSError:
                pass
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def load(self) -> AppConfig:
        """Load configuration from disk with environment fallbacks (never hardcoded secrets)."""
        raw = self._read_raw_config()
        env_vals = self._read_env_file()

        merged: dict[str, Any] = dict(raw)
        if not merged.get("mode"):
            env_mode = self._env_get("ROOMTWIN_MODE", env_vals)
            if env_mode in ("openai_compatible", "agent_zero", "hermes"):
                merged["mode"] = env_mode
        if not merged.get("base_url"):
            env_url = self._env_get("ROOMTWIN_BASE_URL", env_vals)
            if env_url:
                merged["base_url"] = env_url
        if not merged.get("model_name"):
            env_model = self._env_get("ROOMTWIN_MODEL_NAME", env_vals)
            if env_model:
                merged["model_name"] = env_model

        if not str(merged.get("api_key", "")).strip():
            fallback_key = (
                self._env_get("ROOMTWIN_API_KEY", env_vals)
                or self._env_get("OPENAI_API_KEY", env_vals)
            )
            if fallback_key:
                merged["api_key"] = fallback_key

        return AppConfig.model_validate(merged)

    def update(self, patch: dict[str, Any]) -> AppConfig:
        """Merge a partial update into persisted config, preserving secrets unless replaced or cleared."""
        if not isinstance(patch, dict):
            raise TypeError("Config patch must be a dict")

        raw = self._read_raw_config()
        current_disk_key = str(raw.get("api_key", "")).strip()
        current_cfg = self.load()
        data = current_cfg.model_dump()
        # Keep disk-only secret unless explicitly updated; avoid persisting env key unless provided
        data["api_key"] = current_disk_key

        clear_key = bool(patch.get("clear_api_key", False))
        allowed_fields = set(AppConfig.model_fields.keys())

        for key, value in patch.items():
            if key == "clear_api_key" or key not in allowed_fields:
                continue
            if key == "api_key":
                if clear_key:
                    data["api_key"] = ""
                elif value is not None and str(value).strip():
                    data["api_key"] = str(value).strip()
                # Empty or None api_key without clear_api_key preserves existing secret
                continue
            if value is not None:
                data[key] = value

        if clear_key:
            data["api_key"] = ""

        validated = AppConfig.model_validate(data)
        self._atomic_write(validated.model_dump())
        return self.load()

    def public_dict(self) -> dict[str, Any]:
        """Return safe configuration dictionary for HTTP/UI clients (NEVER exposes raw api_key)."""
        cfg = self.load()
        return {
            "mode": cfg.mode,
            "provider_preset": cfg.provider_preset,
            "persona": cfg.persona,
            "base_url": cfg.base_url,
            "model_name": cfg.model_name,
            "system_prompt": cfg.system_prompt,
            "max_steps": cfg.max_steps,
            "demo_mode": cfg.demo_mode,
            "auto_zoom_laptop": cfg.auto_zoom_laptop,
            "tts_audio_url": cfg.tts_audio_url,
            "api_key_set": bool(cfg.api_key),
            "api_key_masked": mask_api_key(cfg.api_key),
        }
