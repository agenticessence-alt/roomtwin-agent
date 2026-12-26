"""Multi-turn Embodied AI Agent Orchestrator for RoomTwin Agent."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import shlex
import shutil
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Union
from urllib.parse import urlparse

import httpx

from backend.config import PERSONA_CATALOG, AppConfig, ConfigStore, is_local_endpoint
from backend.memory import SessionMemory
from backend.tools import RoomToolRegistry

EmitCallback = Callable[[dict[str, Any]], Union[Awaitable[None], None]]

NON_CHAT_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "-tts",
    "embedding",
    "imagen",
    "veo",
    "whisper",
    "audio-",
    "aqa",
    "lyria",
    "realtime",
    "moderation",
    "dall-e",
    "speech",
    "transcribe",
    "bison",
)

RECOMMENDED_CHAT_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "google/gemini-2.5-flash",
    "gpt-4o-mini",
    "claude-3.5-sonnet",
    "llama-3.3-70b-versatile",
)

_UNSUPPORTED_MODEL_HINTS: tuple[str, ...] = (
    "not found",
    "does not exist",
    "not supported",
    "unsupported",
    "modality",
    "modalities",
    "cannot be used for",
    "chat completions",
    "generatecontent",
    "audio",
    "tts",
    "embedding",
)


def is_non_chat_model(model_name: str) -> bool:
    """Return True if a model ID looks like a non-chat (TTS, embedding, image, audio, video) model."""
    lower = str(model_name or "").strip().lower()
    if not lower:
        return False
    return any(sub in lower for sub in NON_CHAT_MODEL_SUBSTRINGS)


def suggest_chat_model(base_url: str) -> str:
    """Suggest a reliable chat-capable model ID based on provider base_url."""
    lower = str(base_url or "").strip().lower()
    if "generativelanguage.googleapis.com" in lower:
        return "gemini-2.5-flash"
    if "openrouter.ai" in lower:
        return "google/gemini-2.5-flash"
    if "api.groq.com" in lower:
        return "llama-3.3-70b-versatile"
    if "api.openai.com" in lower:
        return "gpt-4o-mini"
    if is_local_endpoint(base_url):
        return "llama3.2"
    return "gemini-2.5-flash"


def _recommended_model_sort_key(model_id: str, original_index: int) -> tuple[int, int, int]:
    """Sort key putting recommended chat models first while preserving original order for others."""
    lower = model_id.lower()
    for rank, rec in enumerate(RECOMMENDED_CHAT_MODELS):
        if lower == rec:
            return (0, rank, original_index)
    # Secondary boost for provider-prefixed recommended models (e.g., anthropic/claude-3.5-sonnet)
    suffix = lower.rsplit("/", 1)[-1]
    for rank, rec in enumerate(RECOMMENDED_CHAT_MODELS):
        if suffix == rec:
            return (1, rank, original_index)
    return (2, 0, original_index)


def _format_unsupported_model_error(model_name: str, base_url: str, status_code: int, detail: str = "") -> str:
    suggested = suggest_chat_model(base_url)
    extra = ""
    if is_non_chat_model(model_name):
        extra = " This appears to be a non-chat (TTS/audio/embedding/media) model."
    detail_clean = detail.strip()[:160]
    detail_part = f" Provider detail: {detail_clean}" if detail_clean else ""
    return (
        f"Model '{model_name}' failed with HTTP {status_code} on {base_url} — it was not found or "
        f"does not support chat completions.{extra} Open Settings and switch to a chat model such as "
        f"'{suggested}'.{detail_part}"
    )

JSON_FALLBACK_INSTRUCTION = (
    "\n\nTOOL CALLING PROTOCOL (JSON ONLY):\n"
    "You MUST respond with a single valid JSON object and nothing else.\n"
    "- To call a tool, respond ONLY with:\n"
    '  {"tool": "<tool_name>", "arguments": { ... }}\n'
    "- To give your final answer to the user, respond ONLY with:\n"
    '  {"final_answer": "<your concise helpful response>"}\n'
)


async def _emit(emit: Optional[EmitCallback], event: dict[str, Any]) -> None:
    if emit is None:
        return
    res = emit(event)
    if inspect.isawaitable(res):
        await res


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Best-effort extraction of a top-level JSON object from model text (handling code fences)."""
    raw = str(text or "").strip()
    if not raw:
        return None

    # Strip ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(raw)

    # Also try slicing between first '{' and last '}'
    first_brace = raw.find("{")
    last_brace = raw.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(raw[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _chat_completions_url(base_url: str) -> str:
    clean = str(base_url or "").strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def _models_url(base_url: str) -> str:
    clean = str(base_url or "").strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        clean = clean[: -len("/chat/completions")]
    if clean.endswith("/models"):
        return clean
    return f"{clean}/models"


def _build_provider_headers(cfg: AppConfig, *, include_content_type: bool = True) -> dict[str, str]:
    headers: dict[str, str] = {}
    if include_content_type:
        headers["Content-Type"] = "application/json"
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    if "openrouter.ai" in str(cfg.base_url or "").lower():
        headers["HTTP-Referer"] = "http://127.0.0.1:8090"
        headers["X-Title"] = "RoomTwin Agent"
    return headers


class AgentOrchestrator:
    """Runs embodied multi-turn agent loops across OpenAI-compatible, Agent Zero, Hermes, and Demo modes."""

    def __init__(
        self,
        config_store: ConfigStore,
        memory: SessionMemory,
        tools: RoomToolRegistry,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.config_store = config_store
        self.memory = memory
        self.tools = tools
        self.transport = transport

    def _room_context_addendum(self) -> str:
        scene = self.tools.scanner.load_scene()
        if not scene:
            return "\nCurrent room scan status: NO active scan loaded yet."
        objs = scene.get("objects") or []
        names = ", ".join(str(o.get("name", "")) for o in objs[:15])
        return (
            f"\nActive 3D room scan: '{scene.get('name', scene['scan_id'])}' "
            f"({len(objs)} objects: {names}). "
            f"Virtual laptop pose: {scene.get('laptop_pose')}."
        )

    def _effective_system_prompt(self, cfg: AppConfig) -> str:
        persona = PERSONA_CATALOG.get(cfg.persona) or PERSONA_CATALOG["swarm"]
        persona_section = (
            f"\n\nActive Cyberdeck Persona: {persona['name']} — {persona['tagline']}.\n"
            f"{persona['prompt_addon']}"
        )
        return cfg.system_prompt + persona_section + self._room_context_addendum()

    def _build_openai_messages(
        self,
        session_id: str,
        cfg: AppConfig,
        *,
        json_fallback: bool = False,
    ) -> list[dict[str, Any]]:
        sys_prompt = self._effective_system_prompt(cfg)
        if json_fallback:
            sys_prompt += "\n\n" + self.tools.tool_descriptions_text() + JSON_FALLBACK_INSTRUCTION

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        history = self.memory.get_messages(session_id, limit=40)

        for msg in history:
            role = msg["role"]
            if role == "user":
                messages.append({"role": "user", "content": msg["content"]})
            elif role == "assistant":
                if not json_fallback and msg.get("tool_calls"):
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg["content"] or "",
                            "tool_calls": msg["tool_calls"],
                        }
                    )
                else:
                    if msg["content"]:
                        messages.append({"role": "assistant", "content": msg["content"]})
            elif role == "tool":
                if json_fallback:
                    tool_name = msg.get("name") or "tool"
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[TOOL RESULT: {tool_name}] {msg['content']}",
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": msg.get("tool_call_id") or "call_0",
                            "name": msg.get("name") or "tool",
                            "content": msg["content"],
                        }
                    )
        return messages

    async def _fail_loudly(
        self,
        code: str,
        message: str,
        emit: Optional[EmitCallback],
        session_id: str,
    ) -> dict[str, Any]:
        await _emit(emit, {"type": "error", "code": code, "message": message})
        await _emit(emit, {"type": "state", "state": "idle"})
        return {
            "ok": False,
            "code": code,
            "error": message,
            "message": message,
            "session_id": session_id,
        }

    async def _execute_and_record_tool(
        self,
        session_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        tool_call_id: str,
        emit: Optional[EmitCallback],
        executed_tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        await _emit(emit, {"type": "tool_start", "tool": tool_name, "arguments": arguments})
        result = await self.tools.execute(
            tool_name,
            arguments,
            session_id=session_id,
            emit=emit,
        )
        await _emit(emit, {"type": "tool_result", "tool": tool_name, "result": result})

        self.memory.append_message(
            session_id,
            role="tool",
            content=json.dumps(result, ensure_ascii=False),
            tool_call_id=tool_call_id,
            name=tool_name,
        )
        executed_tools.append({"tool": tool_name, "arguments": arguments, "result": result})
        return result

    async def run_turn(
        self,
        session_id: str,
        user_message: str,
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Execute a complete agent turn for `user_message` and stream real-time events."""
        sid = str(session_id or "default").strip() or "default"
        clean_msg = str(user_message or "").strip()
        if not clean_msg:
            return await self._fail_loudly("empty_message", "Prompt message cannot be empty.", emit, sid)

        self.memory.ensure_session(sid, title=clean_msg[:64])
        self.memory.append_message(sid, role="user", content=clean_msg)

        cfg = self.config_store.load()
        await _emit(emit, {"type": "state", "state": "thinking"})

        if cfg.demo_mode:
            return await self._run_demo_mode(sid, clean_msg, emit)

        if cfg.mode == "openai_compatible":
            return await self._run_openai_compatible(sid, cfg, emit)
        if cfg.mode == "agent_zero":
            return await self._run_agent_zero(sid, clean_msg, cfg, emit)
        if cfg.mode == "hermes":
            return await self._run_hermes(sid, clean_msg, cfg, emit)

        return await self._fail_loudly(
            "llm_unreachable",
            f"Unsupported provider mode '{cfg.mode}'.",
            emit,
            sid,
        )

    # Alias for callers expecting .chat(...)
    chat = run_turn

    # ------------------------------------------------------------------
    # Explicit Demo Mode (runs REAL local spatial & laptop tools offline)
    # ------------------------------------------------------------------

    def _find_mentioned_object(self, text: str) -> Optional[str]:
        scene = self.tools.scanner.load_scene()
        lower = text.lower()
        if scene:
            objects = scene.get("objects") or []
            # Longest names first so "coffee table" / "gaming chair" match before "table" / "chair"
            candidates: list[tuple[int, str, str]] = []
            for obj in objects:
                name = str(obj.get("name", ""))
                label = str(obj.get("label", ""))
                for variant in {name.lower(), name.lower().replace("_", " "), label.lower()}:
                    if variant and variant != "laptop":
                        candidates.append((len(variant), variant, name))
            candidates.sort(key=lambda item: item[0], reverse=True)
            for _, variant, canonical in candidates:
                if variant in lower:
                    return canonical

        if "center" in lower or "middle" in lower:
            return "center"
        if "laptop" in lower:
            return "laptop"

        # Extract phrase after walk to / inspect / go to
        m = re.search(
            r"(?:walk\s+to|go\s+to|move\s+to|inspect|measure|check|examine)\s+(?:the\s+|my\s+)?([a-z0-9_\- ]{2,32})",
            lower,
        )
        if m:
            phrase = re.split(r"\b(?:and|then|please|now)\b", m.group(1))[0].strip()
            if phrase:
                return phrase
        return None

    async def _run_demo_mode(
        self,
        session_id: str,
        user_message: str,
        emit: Optional[EmitCallback],
    ) -> dict[str, Any]:
        lower = user_message.lower()
        executed_tools: list[dict[str, Any]] = []

        async def call_demo_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            call_id = f"demo_{len(executed_tools) + 1}"
            self.memory.append_message(
                session_id,
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    }
                ],
            )
            return await self._execute_and_record_tool(
                session_id,
                name,
                args,
                call_id,
                emit,
                executed_tools,
            )

        url_match = re.search(r"https?://[^\s<>\"']+", user_message, flags=re.IGNORECASE)
        wants_browse = bool(
            url_match
            or any(
                kw in lower
                for kw in (
                    "laptop",
                    "browse",
                    "search",
                    "look up",
                    "lookup",
                    "website",
                    "web ",
                    "google",
                    "duckduckgo",
                    "research",
                )
            )
        )
        wants_inspect = any(
            kw in lower for kw in ("inspect", "measure", "dimension", "size", "how big", "examine", "highlight")
        )
        wants_walk = any(kw in lower for kw in ("walk", "go to", "move to", "navigate", "visit", "head to"))
        wants_list = any(
            kw in lower
            for kw in ("list", "what objects", "what's in", "whats in", "inventory", "around", "furniture", "objects in")
        )

        reply = ""

        if wants_browse and not (wants_inspect and "laptop" not in lower):
            if url_match:
                query_or_url = url_match.group(0).rstrip(".,;)")
            else:
                cleaned_q = re.sub(
                    r"(?:please\s+)?(?:walk\s+to\s+(?:the\s+)?laptop[,\s]*)?"
                    r"(?:and\s+)?(?:open\s+(?:it|the\s+laptop)[,\s]*)?"
                    r"(?:and\s+)?(?:browse|search(?:\s+for)?|look\s+up|lookup|google|research)\s*",
                    "",
                    user_message,
                    flags=re.IGNORECASE,
                ).strip(" .?!\"'")
                query_or_url = cleaned_q or "Intel RealSense D435i spatial AI"

            browse_res = await call_demo_tool("open_laptop_and_browse", {"query_or_url": query_or_url})
            if browse_res.get("ok"):
                if browse_res.get("mode") == "url":
                    reply = (
                        f"I walked to the virtual laptop, opened it, and loaded {browse_res.get('title')} "
                        f"({browse_res.get('url')})."
                    )
                else:
                    cnt = browse_res.get("result_count", len(browse_res.get("results") or []))
                    reply = (
                        f"I walked to the virtual laptop, opened it, and searched for '{query_or_url}'. "
                        f"Found {cnt} live results displayed on the virtual laptop screen."
                    )
            else:
                reply = (
                    f"I walked to the virtual laptop and attempted to browse '{query_or_url}', "
                    f"but hit an issue: {browse_res.get('error', 'unknown error')}"
                )

        elif wants_inspect or wants_walk:
            target = self._find_mentioned_object(user_message)
            if not target:
                list_res = await call_demo_tool("list_room_objects", {})
                objs = list_res.get("objects") or []
                target = objs[0]["name"] if objs else "desk"

            walk_res: Optional[dict[str, Any]] = None
            if wants_walk or (wants_inspect and target != "center"):
                walk_res = await call_demo_tool("walk_to", {"target_name": target})

            inspect_res: Optional[dict[str, Any]] = None
            if wants_inspect:
                inspect_res = await call_demo_tool("inspect_object", {"target_name": target})

            if inspect_res and inspect_res.get("ok"):
                dist_part = (
                    f"after walking {walk_res['distance_m']:.2f} m around obstacles, "
                    if walk_res and walk_res.get("ok")
                    else ""
                )
                reply = (
                    f"In Demo Mode, {dist_part}I inspected {inspect_res['name']}: "
                    f"measured {inspect_res['dimensions_formatted']} at distance {inspect_res['distance_m']:.2f} m."
                )
            elif walk_res and walk_res.get("ok"):
                reply = (
                    f"In Demo Mode, I navigated {walk_res['distance_m']:.2f} m along an obstacle-free A* path "
                    f"to {walk_res['target']}."
                )
            else:
                err = (inspect_res or walk_res or {}).get("error", "Unable to reach target.")
                reply = f"Demo Mode could not complete navigation: {err}"

        elif wants_list:
            list_res = await call_demo_tool("list_room_objects", {})
            if list_res.get("ok"):
                objs = list_res.get("objects") or []
                names = ", ".join(f"{o['name']} ({o['distance_m']:.1f}m)" for o in objs[:8])
                reply = f"In Demo Mode, I see {len(objs)} objects in the active room scan: {names}."
            else:
                reply = list_res.get("error", "No active scan loaded yet. Click 'Sample Room' to load one.")

        else:
            # General prompt in Demo Mode: inspect room + optional quick demo tour
            list_res = await call_demo_tool("list_room_objects", {})
            if list_res.get("ok"):
                objs = list_res.get("objects") or []
                if any(kw in lower for kw in ("tour", "demo", "showcase")):
                    target_name = "desk" if any(o["name"] == "desk" for o in objs) else (objs[0]["name"] if objs else "center")
                    walk_res = await call_demo_tool("walk_to", {"target_name": target_name})
                    insp_res = await call_demo_tool("inspect_object", {"target_name": target_name})
                    reply = (
                        f"Demo Mode tour complete! Scanned {len(objs)} room objects, walked "
                        f"{walk_res.get('distance_m', 0.0):.2f} m to {target_name}, and measured "
                        f"{insp_res.get('dimensions_formatted', 'it')}."
                    )
                else:
                    names = ", ".join(o["name"] for o in objs[:7])
                    reply = (
                        f"Demo Mode is active with {len(objs)} room objects ({names}). "
                        "Ask me to walk to any object, inspect its dimensions, or open the virtual laptop to browse!"
                    )
            else:
                reply = (
                    "Demo Mode is active, but no 3D room scan is loaded yet. "
                    "Click 'Sample Room' or scan with your Intel RealSense D435i!"
                )

        await call_demo_tool("speak", {"text": reply})

        self.memory.append_message(session_id, role="assistant", content=reply)
        await _emit(emit, {"type": "assistant_reply", "text": reply})
        await _emit(emit, {"type": "state", "state": "idle"})

        return {
            "ok": True,
            "reply": reply,
            "demo_mode": True,
            "tool_calls": executed_tools,
            "session_id": session_id,
        }

    # ------------------------------------------------------------------
    # Provider Mode 1: OpenAI-Compatible (Native Tool Calling + Fallback)
    # ------------------------------------------------------------------

    async def _run_openai_compatible(
        self,
        session_id: str,
        cfg: AppConfig,
        emit: Optional[EmitCallback],
    ) -> dict[str, Any]:
        if not cfg.base_url:
            return await self._fail_loudly(
                "llm_unreachable",
                "OpenAI-compatible base_url is not configured. Open Settings to configure an endpoint.",
                emit,
                session_id,
            )

        if not is_local_endpoint(cfg.base_url) and not cfg.api_key:
            return await self._fail_loudly(
                "llm_unreachable",
                (
                    f"API key is missing for remote endpoint '{cfg.base_url}'. "
                    "Configure an API key in Settings or set ROOMTWIN_API_KEY / OPENAI_API_KEY."
                ),
                emit,
                session_id,
            )

        endpoint = _chat_completions_url(cfg.base_url)
        headers = _build_provider_headers(cfg)

        executed_tools: list[dict[str, Any]] = []
        json_fallback = False
        tool_schemas = self.tools.openai_tool_schemas()

        async with httpx.AsyncClient(transport=self.transport, timeout=60.0) as client:
            for step in range(cfg.max_steps):
                messages = self._build_openai_messages(session_id, cfg, json_fallback=json_fallback)
                payload: dict[str, Any] = {
                    "model": cfg.model_name,
                    "messages": messages,
                    "temperature": 0.2,
                }
                if not json_fallback:
                    payload["tools"] = tool_schemas
                    payload["tool_choice"] = "auto"

                try:
                    resp = await client.post(endpoint, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        f"Could not reach LLM at {endpoint}: {exc}",
                        emit,
                        session_id,
                    )

                # Automatic 400/422 fallback from native OpenAI tool calling to JSON-schema tool loop
                if resp.status_code in (400, 422) and not json_fallback:
                    json_fallback = True
                    fallback_messages = self._build_openai_messages(session_id, cfg, json_fallback=True)
                    fallback_payload = {
                        "model": cfg.model_name,
                        "messages": fallback_messages,
                        "temperature": 0.2,
                    }
                    try:
                        resp = await client.post(endpoint, headers=headers, json=fallback_payload)
                    except httpx.HTTPError as exc:
                        return await self._fail_loudly(
                            "llm_unreachable",
                            f"Could not reach LLM during JSON fallback at {endpoint}: {exc}",
                            emit,
                            session_id,
                        )

                if resp.status_code == 404:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        _format_unsupported_model_error(cfg.model_name, endpoint, 404, resp.text or ""),
                        emit,
                        session_id,
                    )

                if resp.status_code >= 400:
                    body_snippet = (resp.text or "")[:300]
                    body_lower = body_snippet.lower()
                    if resp.status_code in (400, 422) and (
                        is_non_chat_model(cfg.model_name)
                        or any(hint in body_lower for hint in _UNSUPPORTED_MODEL_HINTS)
                    ):
                        return await self._fail_loudly(
                            "llm_unreachable",
                            _format_unsupported_model_error(cfg.model_name, endpoint, resp.status_code, body_snippet),
                            emit,
                            session_id,
                        )
                    return await self._fail_loudly(
                        "llm_unreachable",
                        f"LLM endpoint returned HTTP {resp.status_code}: {body_snippet}",
                        emit,
                        session_id,
                    )

                try:
                    data = resp.json()
                except Exception as exc:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        f"LLM returned invalid JSON response: {exc}",
                        emit,
                        session_id,
                    )

                choices = data.get("choices") or []
                if not choices:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        "LLM response contained no choices.",
                        emit,
                        session_id,
                    )

                message = choices[0].get("message") or {}
                content = str(message.get("content") or "").strip()
                native_tool_calls = message.get("tool_calls") or []

                # Case A: Native OpenAI tool_calls
                if native_tool_calls:
                    normalized_tool_calls: list[dict[str, Any]] = []
                    for idx, tc in enumerate(native_tool_calls):
                        tc_copy = dict(tc) if isinstance(tc, dict) else {}
                        if not tc_copy.get("id"):
                            tc_copy["id"] = f"call_{step}_{idx}"
                        normalized_tool_calls.append(tc_copy)

                    self.memory.append_message(
                        session_id,
                        role="assistant",
                        content=content,
                        tool_calls=normalized_tool_calls,
                    )
                    for idx, tc in enumerate(normalized_tool_calls):
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "").strip()
                        raw_args = fn.get("arguments", "{}")
                        if isinstance(raw_args, str):
                            try:
                                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                            except json.JSONDecodeError:
                                parsed_args = {}
                        elif isinstance(raw_args, dict):
                            parsed_args = raw_args
                        else:
                            parsed_args = {}

                        call_id = str(tc.get("id") or f"call_{step}_{idx}")
                        await self._execute_and_record_tool(
                            session_id,
                            t_name,
                            parsed_args,
                            call_id,
                            emit,
                            executed_tools,
                        )
                    await _emit(emit, {"type": "state", "state": "thinking"})
                    continue

                # Case B: Inline JSON-schema tool call or final_answer envelope
                parsed_obj = _extract_json_object(content)
                if parsed_obj is not None:
                    if "tool" in parsed_obj and isinstance(parsed_obj.get("tool"), str):
                        t_name = parsed_obj["tool"].strip()
                        t_args = parsed_obj.get("arguments")
                        if not isinstance(t_args, dict):
                            t_args = {}
                        call_id = f"json_call_{step}"
                        self.memory.append_message(
                            session_id,
                            role="assistant",
                            content=json.dumps({"tool": t_name, "arguments": t_args}, ensure_ascii=False),
                        )
                        await self._execute_and_record_tool(
                            session_id,
                            t_name,
                            t_args,
                            call_id,
                            emit,
                            executed_tools,
                        )
                        await _emit(emit, {"type": "state", "state": "thinking"})
                        continue

                    if "final_answer" in parsed_obj:
                        final_text = str(parsed_obj["final_answer"]).strip()
                        self.memory.append_message(session_id, role="assistant", content=final_text)
                        await _emit(emit, {"type": "assistant_reply", "text": final_text})
                        await _emit(emit, {"type": "state", "state": "idle"})
                        return {
                            "ok": True,
                            "reply": final_text,
                            "tool_calls": executed_tools,
                            "used_json_fallback": json_fallback,
                            "session_id": session_id,
                        }

                # Case C: Direct assistant text reply
                final_text = content or "Done."
                self.memory.append_message(session_id, role="assistant", content=final_text)
                await _emit(emit, {"type": "assistant_reply", "text": final_text})
                await _emit(emit, {"type": "state", "state": "idle"})
                return {
                    "ok": True,
                    "reply": final_text,
                    "tool_calls": executed_tools,
                    "used_json_fallback": json_fallback,
                    "session_id": session_id,
                }

        # Max steps reached without final text: synthesize concise completion
        final_text = "Completed the requested room actions."
        if executed_tools:
            last_res = executed_tools[-1].get("result") or {}
            if isinstance(last_res, dict) and last_res.get("summary"):
                final_text = str(last_res["summary"])
        self.memory.append_message(session_id, role="assistant", content=final_text)
        await _emit(emit, {"type": "assistant_reply", "text": final_text})
        await _emit(emit, {"type": "state", "state": "idle"})
        return {
            "ok": True,
            "reply": final_text,
            "tool_calls": executed_tools,
            "used_json_fallback": json_fallback,
            "session_id": session_id,
        }

    # ------------------------------------------------------------------
    # Provider Mode 2: Agent Zero (REST / Webhook Proxy)
    # ------------------------------------------------------------------

    async def _run_agent_zero(
        self,
        session_id: str,
        user_message: str,
        cfg: AppConfig,
        emit: Optional[EmitCallback],
    ) -> dict[str, Any]:
        if not cfg.base_url:
            return await self._fail_loudly(
                "llm_unreachable",
                "Agent Zero webhook base_url is not configured.",
                emit,
                session_id,
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
            headers["X-API-Key"] = cfg.api_key

        executed_tools: list[dict[str, Any]] = []
        current_prompt = user_message

        async with httpx.AsyncClient(transport=self.transport, timeout=60.0) as client:
            for step in range(cfg.max_steps):
                payload = {
                    "session_id": session_id,
                    "context_id": session_id,
                    "message": current_prompt,
                    "system_prompt": self._effective_system_prompt(cfg),
                    "model": cfg.model_name,
                    "tools": self.tools.openai_tool_schemas(),
                    "tool_results": executed_tools,
                }
                try:
                    resp = await client.post(cfg.base_url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        f"Could not reach Agent Zero endpoint '{cfg.base_url}': {exc}",
                        emit,
                        session_id,
                    )

                if resp.status_code >= 400:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        f"Agent Zero returned HTTP {resp.status_code}: {(resp.text or '')[:300]}",
                        emit,
                        session_id,
                    )

                try:
                    data = resp.json()
                except Exception:
                    data = {"response": resp.text.strip()}

                # Optional tool execution delegation from Agent Zero
                if isinstance(data, dict) and data.get("tool"):
                    t_name = str(data["tool"]).strip()
                    t_args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
                    res = await self._execute_and_record_tool(
                        session_id,
                        t_name,
                        t_args,
                        f"az_{step}",
                        emit,
                        executed_tools,
                    )
                    current_prompt = f"[TOOL RESULT: {t_name}] {json.dumps(res, ensure_ascii=False)}"
                    await _emit(emit, {"type": "state", "state": "thinking"})
                    continue

                if isinstance(data, dict) and isinstance(data.get("tool_calls"), list) and data["tool_calls"]:
                    results_batch = []
                    for idx, tc in enumerate(data["tool_calls"]):
                        fn = tc.get("function") if isinstance(tc, dict) and "function" in tc else tc
                        t_name = str((fn or {}).get("name") or (fn or {}).get("tool") or "").strip()
                        raw_args = (fn or {}).get("arguments", {})
                        if isinstance(raw_args, str):
                            try:
                                parsed_args = json.loads(raw_args)
                            except json.JSONDecodeError:
                                parsed_args = {}
                        else:
                            parsed_args = raw_args if isinstance(raw_args, dict) else {}
                        res = await self._execute_and_record_tool(
                            session_id,
                            t_name,
                            parsed_args,
                            f"az_{step}_{idx}",
                            emit,
                            executed_tools,
                        )
                        results_batch.append({"tool": t_name, "result": res})
                    current_prompt = f"[TOOL RESULTS] {json.dumps(results_batch, ensure_ascii=False)}"
                    await _emit(emit, {"type": "state", "state": "thinking"})
                    continue

                reply = ""
                if isinstance(data, dict):
                    for key in ("final_answer", "response", "reply", "message", "content", "text", "answer"):
                        if data.get(key):
                            reply = str(data[key]).strip()
                            break
                    if not reply:
                        reply = json.dumps(data, ensure_ascii=False)
                else:
                    reply = str(data).strip()

                self.memory.append_message(session_id, role="assistant", content=reply)
                await _emit(emit, {"type": "assistant_reply", "text": reply})
                await _emit(emit, {"type": "state", "state": "idle"})
                return {
                    "ok": True,
                    "reply": reply,
                    "mode": "agent_zero",
                    "tool_calls": executed_tools,
                    "session_id": session_id,
                }

        reply = "Agent Zero reached max_steps."
        self.memory.append_message(session_id, role="assistant", content=reply)
        await _emit(emit, {"type": "assistant_reply", "text": reply})
        await _emit(emit, {"type": "state", "state": "idle"})
        return {"ok": True, "reply": reply, "mode": "agent_zero", "tool_calls": executed_tools, "session_id": session_id}

    # ------------------------------------------------------------------
    # Provider Mode 3: Hermes (HTTP Gateway OR Safe cli:<cmd> Subprocess)
    # ------------------------------------------------------------------

    async def _run_hermes(
        self,
        session_id: str,
        user_message: str,
        cfg: AppConfig,
        emit: Optional[EmitCallback],
    ) -> dict[str, Any]:
        if not cfg.base_url:
            return await self._fail_loudly(
                "llm_unreachable",
                "Hermes endpoint or cli:<cmd> is not configured.",
                emit,
                session_id,
            )

        if cfg.base_url.startswith("cli:"):
            return await self._run_hermes_cli(session_id, user_message, cfg, emit)

        # Hermes HTTP gateway
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        executed_tools: list[dict[str, Any]] = []
        current_prompt = user_message

        async with httpx.AsyncClient(transport=self.transport, timeout=60.0) as client:
            for step in range(cfg.max_steps):
                payload = {
                    "session_id": session_id,
                    "message": current_prompt,
                    "model": cfg.model_name,
                    "system_prompt": self._effective_system_prompt(cfg),
                    "tools": self.tools.openai_tool_schemas(),
                }
                try:
                    resp = await client.post(cfg.base_url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        f"Could not reach Hermes gateway '{cfg.base_url}': {exc}",
                        emit,
                        session_id,
                    )

                if resp.status_code >= 400:
                    return await self._fail_loudly(
                        "llm_unreachable",
                        f"Hermes gateway returned HTTP {resp.status_code}: {(resp.text or '')[:300]}",
                        emit,
                        session_id,
                    )

                try:
                    data = resp.json()
                except Exception:
                    data = {"reply": resp.text.strip()}

                if isinstance(data, dict) and data.get("tool"):
                    t_name = str(data["tool"]).strip()
                    t_args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
                    res = await self._execute_and_record_tool(
                        session_id,
                        t_name,
                        t_args,
                        f"hermes_{step}",
                        emit,
                        executed_tools,
                    )
                    current_prompt = f"[TOOL RESULT: {t_name}] {json.dumps(res, ensure_ascii=False)}"
                    await _emit(emit, {"type": "state", "state": "thinking"})
                    continue

                reply = ""
                if isinstance(data, dict):
                    for key in ("final_answer", "reply", "response", "message", "content", "text", "output"):
                        if data.get(key):
                            reply = str(data[key]).strip()
                            break
                    if not reply:
                        reply = json.dumps(data, ensure_ascii=False)
                else:
                    reply = str(data).strip()

                self.memory.append_message(session_id, role="assistant", content=reply)
                await _emit(emit, {"type": "assistant_reply", "text": reply})
                await _emit(emit, {"type": "state", "state": "idle"})
                return {
                    "ok": True,
                    "reply": reply,
                    "mode": "hermes",
                    "tool_calls": executed_tools,
                    "session_id": session_id,
                }

        reply = "Hermes reached max_steps."
        self.memory.append_message(session_id, role="assistant", content=reply)
        await _emit(emit, {"type": "assistant_reply", "text": reply})
        await _emit(emit, {"type": "state", "state": "idle"})
        return {"ok": True, "reply": reply, "mode": "hermes", "tool_calls": executed_tools, "session_id": session_id}

    async def _run_hermes_cli(
        self,
        session_id: str,
        user_message: str,
        cfg: AppConfig,
        emit: Optional[EmitCallback],
    ) -> dict[str, Any]:
        cmd_str = cfg.base_url[4:].strip()
        try:
            argv = shlex.split(cmd_str)
        except ValueError as exc:
            return await self._fail_loudly(
                "llm_unreachable",
                f"Invalid Hermes CLI command syntax: {exc}",
                emit,
                session_id,
            )

        if not argv:
            return await self._fail_loudly(
                "llm_unreachable",
                "Hermes CLI command after 'cli:' cannot be empty.",
                emit,
                session_id,
            )

        executed_tools: list[dict[str, Any]] = []
        current_prompt = user_message

        for step in range(cfg.max_steps):
            stdin_payload = json.dumps(
                {
                    "session_id": session_id,
                    "message": current_prompt,
                    "model": cfg.model_name,
                    "system_prompt": self._effective_system_prompt(cfg),
                    "tools": self.tools.openai_tool_schemas(),
                },
                ensure_ascii=False,
            ).encode("utf-8")

            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as exc:
                return await self._fail_loudly(
                    "llm_unreachable",
                    f"Failed to launch Hermes CLI '{argv[0]}': {exc}",
                    emit,
                    session_id,
                )

            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(stdin_payload), timeout=30.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return await self._fail_loudly(
                    "llm_unreachable",
                    f"Hermes CLI '{argv[0]}' timed out after 30s.",
                    emit,
                    session_id,
                )

            if proc.returncode != 0:
                stderr_txt = stderr_b.decode("utf-8", errors="replace").strip()[:300]
                return await self._fail_loudly(
                    "llm_unreachable",
                    f"Hermes CLI exited with code {proc.returncode}: {stderr_txt}",
                    emit,
                    session_id,
                )

            stdout_txt = stdout_b.decode("utf-8", errors="replace").strip()
            parsed = _extract_json_object(stdout_txt)
            if parsed is not None:
                if "tool" in parsed and isinstance(parsed.get("tool"), str):
                    t_name = parsed["tool"].strip()
                    t_args = parsed.get("arguments") if isinstance(parsed.get("arguments"), dict) else {}
                    res = await self._execute_and_record_tool(
                        session_id,
                        t_name,
                        t_args,
                        f"hermes_cli_{step}",
                        emit,
                        executed_tools,
                    )
                    current_prompt = f"[TOOL RESULT: {t_name}] {json.dumps(res, ensure_ascii=False)}"
                    await _emit(emit, {"type": "state", "state": "thinking"})
                    continue

                for key in ("final_answer", "reply", "response", "message", "content", "text"):
                    if parsed.get(key):
                        stdout_txt = str(parsed[key]).strip()
                        break

            reply = stdout_txt or "Done."
            self.memory.append_message(session_id, role="assistant", content=reply)
            await _emit(emit, {"type": "assistant_reply", "text": reply})
            await _emit(emit, {"type": "state", "state": "idle"})
            return {
                "ok": True,
                "reply": reply,
                "mode": "hermes",
                "transport": "cli",
                "tool_calls": executed_tools,
                "session_id": session_id,
            }

        reply = "Hermes CLI reached max_steps."
        self.memory.append_message(session_id, role="assistant", content=reply)
        await _emit(emit, {"type": "assistant_reply", "text": reply})
        await _emit(emit, {"type": "state", "state": "idle"})
        return {"ok": True, "reply": reply, "mode": "hermes", "tool_calls": executed_tools, "session_id": session_id}

    # ------------------------------------------------------------------
    # Provider Connection Test
    # ------------------------------------------------------------------

    async def test_connection(self, override_config: Optional[AppConfig] = None) -> dict[str, Any]:
        """Verify connectivity to the configured LLM / Agent Zero / Hermes provider."""
        cfg = override_config or self.config_store.load()

        if cfg.mode == "hermes" and cfg.base_url.startswith("cli:"):
            cmd_str = cfg.base_url[4:].strip()
            try:
                argv = shlex.split(cmd_str)
            except ValueError as exc:
                return {"ok": False, "code": "llm_unreachable", "message": f"Invalid CLI syntax: {exc}"}
            if not argv:
                return {"ok": False, "code": "llm_unreachable", "message": "Empty Hermes CLI command."}
            exe = argv[0]
            if shutil.which(exe) or Path(exe).is_file():
                return {
                    "ok": True,
                    "mode": "hermes",
                    "message": f"Hermes CLI executable '{exe}' found.",
                }
            return {
                "ok": False,
                "code": "llm_unreachable",
                "message": f"Hermes CLI executable '{exe}' not found on PATH.",
            }

        if not cfg.base_url:
            return {"ok": False, "code": "llm_unreachable", "message": "Base URL is empty."}

        if cfg.mode == "openai_compatible" and not is_local_endpoint(cfg.base_url) and not cfg.api_key:
            return {
                "ok": False,
                "code": "missing_api_key",
                "message": f"API key is required for remote endpoint '{cfg.base_url}'.",
            }

        headers = _build_provider_headers(cfg)

        async with httpx.AsyncClient(transport=self.transport, timeout=10.0) as client:
            if cfg.mode == "openai_compatible":
                models_endpoint = _models_url(cfg.base_url)
                models_ok = False
                models_status = 0
                try:
                    resp = await client.get(models_endpoint, headers=headers)
                    models_status = resp.status_code
                    if resp.status_code in (401, 403):
                        return {
                            "ok": False,
                            "code": "llm_unreachable",
                            "message": f"Authentication rejected (HTTP {resp.status_code}). Check your API key.",
                        }
                    if resp.status_code < 400:
                        models_ok = True
                except httpx.HTTPError as exc:
                    return {
                        "ok": False,
                        "code": "llm_unreachable",
                        "message": f"Cannot reach {models_endpoint}: {exc}",
                    }

                # When a model_name is configured, run a real lightweight 1-token chat completion probe
                # so non-chat / missing models (e.g. *-tts, embedding) fail immediately with an actionable message.
                if cfg.model_name:
                    chat_endpoint = _chat_completions_url(cfg.base_url)
                    try:
                        chat_resp = await client.post(
                            chat_endpoint,
                            headers=headers,
                            json={
                                "model": cfg.model_name,
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 1,
                                "temperature": 0,
                            },
                        )
                    except httpx.HTTPError as exc:
                        return {
                            "ok": False,
                            "code": "llm_unreachable",
                            "message": f"Cannot reach {chat_endpoint}: {exc}",
                        }

                    if chat_resp.status_code < 400:
                        return {
                            "ok": True,
                            "mode": cfg.mode,
                            "base_url": cfg.base_url,
                            "model_name": cfg.model_name,
                            "message": (
                                f"Connected to {cfg.base_url} and verified chat model "
                                f"'{cfg.model_name}' (HTTP {chat_resp.status_code})."
                            ),
                        }

                    if chat_resp.status_code in (401, 403):
                        return {
                            "ok": False,
                            "code": "llm_unreachable",
                            "message": f"Authentication rejected on /chat/completions (HTTP {chat_resp.status_code}). Check your API key.",
                        }

                    chat_body = (chat_resp.text or "")[:300]
                    chat_lower = chat_body.lower()
                    if chat_resp.status_code == 404 or (
                        chat_resp.status_code in (400, 422)
                        and (
                            is_non_chat_model(cfg.model_name)
                            or any(hint in chat_lower for hint in _UNSUPPORTED_MODEL_HINTS)
                        )
                    ):
                        return {
                            "ok": False,
                            "code": "llm_model_not_supported",
                            "base_url": cfg.base_url,
                            "model_name": cfg.model_name,
                            "suggested_model": suggest_chat_model(cfg.base_url),
                            "message": _format_unsupported_model_error(
                                cfg.model_name,
                                cfg.base_url,
                                chat_resp.status_code,
                                chat_body,
                            ),
                        }

                    return {
                        "ok": False,
                        "code": "llm_unreachable",
                        "message": f"Chat probe returned HTTP {chat_resp.status_code}: {chat_body[:200]}",
                    }

                if models_ok:
                    return {
                        "ok": True,
                        "mode": cfg.mode,
                        "base_url": cfg.base_url,
                        "model_name": cfg.model_name,
                        "message": f"Connected to {cfg.base_url} (HTTP {models_status}).",
                    }

                return {
                    "ok": False,
                    "code": "llm_unreachable",
                    "message": f"Endpoint {models_endpoint} returned HTTP {models_status}.",
                }

            # Agent Zero or Hermes HTTP gateway probe
            try:
                parsed = urlparse(cfg.base_url)
                health_url = f"{parsed.scheme}://{parsed.netloc}/health" if parsed.scheme and parsed.netloc else cfg.base_url
                resp = await client.get(cfg.base_url, headers=headers)
                if resp.status_code in (401, 403):
                    return {
                        "ok": False,
                        "code": "llm_unreachable",
                        "message": f"Gateway rejected credentials (HTTP {resp.status_code}).",
                    }
                if resp.status_code < 500:
                    return {
                        "ok": True,
                        "mode": cfg.mode,
                        "base_url": cfg.base_url,
                        "message": f"Reachable ({cfg.mode}, HTTP {resp.status_code}).",
                    }
                # Try /health if root returned 5xx
                hresp = await client.get(health_url, headers=headers)
                if hresp.status_code < 400:
                    return {
                        "ok": True,
                        "mode": cfg.mode,
                        "base_url": cfg.base_url,
                        "message": f"Gateway healthy ({health_url}).",
                    }
                return {
                    "ok": False,
                    "code": "llm_unreachable",
                    "message": f"Gateway returned HTTP {resp.status_code}.",
                }
            except httpx.HTTPError as exc:
                return {
                    "ok": False,
                    "code": "llm_unreachable",
                    "message": f"Cannot reach {cfg.base_url}: {exc}",
                }

    async def list_remote_models(self, override_config: Optional[AppConfig] = None) -> dict[str, Any]:
        """Fetch available model IDs from GET {base_url}/models using server-side credentials."""
        cfg = override_config or self.config_store.load()

        if not cfg.base_url:
            return {
                "ok": False,
                "code": "llm_unreachable",
                "models": [],
                "message": "Base URL is empty.",
            }

        if cfg.base_url.startswith("cli:"):
            return {
                "ok": False,
                "code": "unsupported_mode",
                "models": [],
                "message": "CLI mode does not expose a remote /models endpoint.",
            }

        if cfg.mode == "openai_compatible" and not is_local_endpoint(cfg.base_url) and not cfg.api_key:
            return {
                "ok": False,
                "code": "missing_api_key",
                "models": [],
                "message": f"API key is required to fetch models from '{cfg.base_url}'.",
            }

        models_endpoint = _models_url(cfg.base_url)
        headers = _build_provider_headers(cfg, include_content_type=False)

        async with httpx.AsyncClient(transport=self.transport, timeout=10.0) as client:
            try:
                resp = await client.get(models_endpoint, headers=headers)
            except httpx.HTTPError as exc:
                return {
                    "ok": False,
                    "code": "llm_unreachable",
                    "models": [],
                    "message": f"Cannot reach {models_endpoint}: {exc}",
                }

        if resp.status_code in (401, 403):
            return {
                "ok": False,
                "code": "llm_unreachable",
                "models": [],
                "message": f"Authentication rejected (HTTP {resp.status_code}). Check your API key.",
            }

        if resp.status_code >= 400:
            return {
                "ok": False,
                "code": "llm_unreachable",
                "models": [],
                "message": f"Endpoint returned HTTP {resp.status_code}: {(resp.text or '')[:200]}",
            }

        try:
            payload = resp.json()
        except Exception as exc:
            return {
                "ok": False,
                "code": "llm_unreachable",
                "models": [],
                "message": f"Invalid JSON from {models_endpoint}: {exc}",
            }

        raw_items: list[Any] = []
        if isinstance(payload, dict):
            if isinstance(payload.get("data"), list):
                raw_items = payload["data"]
            elif isinstance(payload.get("models"), list):
                raw_items = payload["models"]
        elif isinstance(payload, list):
            raw_items = payload

        is_gemini = "generativelanguage.googleapis.com" in cfg.base_url.lower()
        seen: set[str] = set()
        raw_chat_ids: list[str] = []
        filtered_out = 0
        for item in raw_items:
            if isinstance(item, str):
                mid = item.strip()
            elif isinstance(item, dict):
                mid = str(item.get("id") or item.get("name") or "").strip()
            else:
                continue
            if not mid:
                continue
            if is_gemini and mid.startswith("models/"):
                mid = mid[len("models/") :]
            if not mid or mid in seen:
                continue
            seen.add(mid)
            if is_non_chat_model(mid):
                filtered_out += 1
                continue
            raw_chat_ids.append(mid)

        ranked_pairs = sorted(
            enumerate(raw_chat_ids),
            key=lambda pair: _recommended_model_sort_key(pair[1], pair[0]),
        )
        model_ids = [mid for _, mid in ranked_pairs[:300]]

        return {
            "ok": True,
            "base_url": cfg.base_url,
            "models": model_ids,
            "count": len(model_ids),
            "filtered_out": filtered_out,
            "message": f"Fetched {len(model_ids)} chat models from {models_endpoint}.",
        }
