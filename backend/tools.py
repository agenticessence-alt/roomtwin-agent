"""Embodied 3D spatial tools and Virtual Laptop web browsing for RoomTwin Agent."""

from __future__ import annotations

import difflib
import html
import inspect
import ipaddress
import math
import re
import socket
from html.parser import HTMLParser
from typing import Any, Awaitable, Callable, Optional, Union
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

from backend.config import ConfigStore
from backend.pathfinding import find_nearest_free, grid_to_world, plan_path, world_to_grid
from backend.scanner import RoomScanner

EmitCallback = Callable[[dict[str, Any]], Union[Awaitable[None], None]]

DEFAULT_AVATAR_POSE: dict[str, Any] = {
    "position": [0.0, 0.0, 1.4],
    "yaw": 0.0,
}

BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 RoomTwinAgent/1.0"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "0.0.0.0",
    "::1",
    "::",
    "metadata.google.internal",
    "metadata",
    "instance-data",
}

_BLOCKED_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
)


class SSRFBlockedError(ValueError):
    """Raised when a target URL points to a disallowed private, loopback, or link-local host."""


async def _emit(emit: Optional[EmitCallback], event: dict[str, Any]) -> None:
    if emit is None:
        return
    result = emit(event)
    if inspect.isawaitable(result):
        await result


def _is_forbidden_ip(ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_safe_public_url(url: str, *, resolve_dns: bool = True) -> str:
    """Validate an http(s) URL and block loopback, private, and link-local SSRF targets."""
    raw = str(url or "").strip()
    if not raw:
        raise SSRFBlockedError("URL cannot be empty.")

    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SSRFBlockedError(f"Unsupported URL scheme '{scheme or 'none'}'; only http and https are allowed.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SSRFBlockedError("URL must include a valid hostname.")

    if host in _BLOCKED_HOSTNAMES or any(host.endswith(suffix) for suffix in _BLOCKED_SUFFIXES):
        raise SSRFBlockedError(f"Blocked access to local/private host '{host}'.")

    # Check numeric IP literals directly (including IPv4 and IPv6)
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise SSRFBlockedError(f"Blocked access to private/loopback/link-local IP '{host}'.")
        return raw

    # Reject obfuscated decimal/hex single-label IPv4 literals (e.g. 2130706433 or 0x7f000001)
    if "." not in host and host.isdigit():
        raise SSRFBlockedError(f"Blocked ambiguous numeric host '{host}'.")
    if host.startswith("0x"):
        raise SSRFBlockedError(f"Blocked hexadecimal host '{host}'.")

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror:
            # Let caller surface clean network/DNS failure if unresolvable
            infos = []
        for info in infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            addr_str = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
            except ValueError:
                continue
            if _is_forbidden_ip(resolved_ip):
                raise SSRFBlockedError(
                    f"Blocked host '{host}' because it resolves to non-public IP '{resolved_ip}'."
                )

    return raw


def check_embeddable_headers(headers: httpx.Headers) -> bool:
    """Inspect X-Frame-Options and CSP frame-ancestors to determine iframe embeddability."""
    xfo = (headers.get("x-frame-options") or "").strip().lower()
    if xfo:
        if "deny" in xfo or "sameorigin" in xfo or "allow-from" in xfo:
            return False

    csp = headers.get("content-security-policy") or ""
    if csp:
        for directive in csp.split(";"):
            part = directive.strip()
            if part.lower().startswith("frame-ancestors"):
                tokens = part.split()[1:]
                normalized = [t.strip().lower().strip("'\"") for t in tokens]
                if not normalized:
                    return False
                if "*" in normalized:
                    continue
                # Any restrictive frame-ancestors ('none', 'self', specific origins) blocks cross-origin embedding
                return False

    return True


class _ReadableHTMLParser(HTMLParser):
    """Strip scripts/styles and extract title + readable text from HTML."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "template", "head"}
    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
        elif t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth == 0 and data.strip():
            self.text_parts.append(data)


def extract_readable_html(raw_html: str, max_chars: int = 3000) -> tuple[str, str]:
    """Return (title, readable_summary) stripped from HTML text."""
    parser = _ReadableHTMLParser()
    try:
        parser.feed(raw_html or "")
        parser.close()
    except Exception:
        pass

    title = re.sub(r"\s+", " ", "".join(parser.title_parts)).strip()
    raw_text = " ".join(parser.text_parts)
    # Normalize blank lines while preserving paragraph breaks
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return title, cleaned


def _unwrap_ddg_url(href: str) -> str:
    cleaned = html.unescape(str(href or "").strip())
    if not cleaned:
        return ""
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    parsed = urlparse(cleaned)
    if "duckduckgo.com" in (parsed.hostname or "").lower() and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return unquote(uddg[0])
    return cleaned


class _DDGResultParser(HTMLParser):
    """Parse DuckDuckGo HTML and Lite search result pages into [{title, url, snippet}]."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._capturing_title = False
        self._capturing_snippet = False
        self._current_url = ""
        self._title_buf: list[str] = []
        self._snippet_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())

        if t == "a" and ("result__a" in classes or "result-link" in classes):
            self._capturing_title = True
            self._current_url = _unwrap_ddg_url(attr_map.get("href", ""))
            self._title_buf = []
        elif ("result__snippet" in classes or "result-snippet" in classes) and t in ("a", "div", "td", "span"):
            self._capturing_snippet = True
            self._snippet_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._capturing_title:
            self._capturing_title = False
            title = re.sub(r"\s+", " ", "".join(self._title_buf)).strip()
            url = self._current_url
            if title and url and url.startswith(("http://", "https://")):
                self.results.append({"title": title, "url": url, "snippet": ""})
        elif self._capturing_snippet and t in ("a", "div", "td", "span"):
            self._capturing_snippet = False
            snippet = re.sub(r"\s+", " ", "".join(self._snippet_buf)).strip()
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._capturing_title:
            self._title_buf.append(data)
        elif self._capturing_snippet:
            self._snippet_buf.append(data)


def parse_duckduckgo_results(raw_html: str, max_results: int = 8) -> list[dict[str, str]]:
    """Extract search results from DuckDuckGo HTML or Lite pages."""
    parser = _DDGResultParser()
    try:
        parser.feed(raw_html or "")
        parser.close()
    except Exception:
        pass

    deduped: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in parser.results:
        url = item["url"]
        if url in seen_urls:
            continue
        seen_urls.add(url)
        deduped.append(item)
        if len(deduped) >= max_results:
            break
    return deduped


def _normalize_name(text: str) -> str:
    cleaned = re.sub(r"[_\-/]+", " ", str(text or "").strip().lower())
    cleaned = re.sub(r"[^a-z0-9\s]", "", cleaned)
    cleaned = re.sub(r"^(?:the|my|a|an|this|that)\s+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class RoomToolRegistry:
    """Manages embodied room state and all 5 spatial + virtual laptop agent tools."""

    def __init__(
        self,
        scanner: RoomScanner,
        config_store: Optional[ConfigStore] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.scanner = scanner
        self.config_store = config_store
        self.transport = transport

        self._session_poses: dict[str, dict[str, Any]] = {}
        self._session_scan_ids: dict[str, Optional[str]] = {}
        self._session_laptop_open: dict[str, bool] = {}

    def _validate_pose_for_scene(
        self,
        pose: dict[str, Any],
        scene: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        pos = list(pose.get("position", DEFAULT_AVATAR_POSE["position"]))
        if len(pos) < 3:
            pos = list(DEFAULT_AVATAR_POSE["position"])
        yaw = float(pose.get("yaw", 0.0))

        if not scene:
            return {
                "position": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
                "yaw": round(yaw, 4),
            }

        floor_y = float(scene.get("floor_y", 0.0))
        occ = scene.get("occupancy_grid") or {}
        grid = occ.get("grid")
        if grid and isinstance(grid, list) and grid[0]:
            col, row = world_to_grid(pos[0], pos[2], occ)
            if grid[row][col] != 0:
                nearest = find_nearest_free(col, row, grid, max_radius=25)
                if nearest is not None:
                    wx, wz = grid_to_world(nearest[0], nearest[1], occ)
                    pos = [wx, floor_y, wz]
                else:
                    pos = [float(pos[0]), floor_y, float(pos[2])]
            else:
                pos = [float(pos[0]), floor_y, float(pos[2])]
        else:
            pos = [float(pos[0]), floor_y, float(pos[2])]

        return {
            "position": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
            "yaw": round(yaw, 4),
        }

    def get_agent_pose(self, session_id: str = "default") -> dict[str, Any]:
        """Return validated embodied avatar pose for `session_id`, resetting when the active scan changes."""
        sid = session_id or "default"
        scene = self.scanner.load_scene()
        active_scan_id = scene.get("scan_id") if scene else None

        if sid not in self._session_poses or self._session_scan_ids.get(sid) != active_scan_id:
            base_pose = (
                scene.get("default_avatar_pose")
                if scene and isinstance(scene.get("default_avatar_pose"), dict)
                else DEFAULT_AVATAR_POSE
            )
            validated = self._validate_pose_for_scene(base_pose, scene)
            self._session_poses[sid] = validated
            self._session_scan_ids[sid] = active_scan_id
            return {"position": list(validated["position"]), "yaw": validated["yaw"]}

        validated = self._validate_pose_for_scene(self._session_poses[sid], scene)
        self._session_poses[sid] = validated
        return {"position": list(validated["position"]), "yaw": validated["yaw"]}

    def set_agent_pose(
        self,
        position: list[float],
        yaw: float = 0.0,
        session_id: str = "default",
    ) -> dict[str, Any]:
        sid = session_id or "default"
        scene = self.scanner.load_scene()
        active_scan_id = scene.get("scan_id") if scene else None
        pose = {
            "position": [round(float(position[0]), 4), round(float(position[1]), 4), round(float(position[2]), 4)],
            "yaw": round(float(yaw), 4),
        }
        self._session_poses[sid] = pose
        self._session_scan_ids[sid] = active_scan_id
        return {"position": list(pose["position"]), "yaw": pose["yaw"]}

    def reset_poses(self) -> None:
        """Clear cached per-session poses (called when a new scan is generated or activated)."""
        self._session_poses.clear()
        self._session_scan_ids.clear()
        self._session_laptop_open.clear()

    @property
    def agent_pose(self) -> dict[str, Any]:
        return self.get_agent_pose("default")

    @agent_pose.setter
    def agent_pose(self, value: dict[str, Any]) -> None:
        pos = value.get("position", DEFAULT_AVATAR_POSE["position"])
        yaw = float(value.get("yaw", 0.0))
        self.set_agent_pose(pos, yaw, session_id="default")

    def is_laptop_open(self, session_id: str = "default") -> bool:
        return bool(self._session_laptop_open.get(session_id or "default", False))

    def set_laptop_open(self, is_open: bool, session_id: str = "default") -> None:
        self._session_laptop_open[session_id or "default"] = bool(is_open)

    @property
    def laptop_open(self) -> bool:
        return self.is_laptop_open("default")

    @laptop_open.setter
    def laptop_open(self, value: bool) -> None:
        self.set_laptop_open(bool(value), session_id="default")

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling tool schemas for all 5 RoomTwin tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_room_objects",
                    "description": (
                        "List all scanned semantic objects in the active 3D room scan along with their "
                        "positions, dimensions, confidence, real Euclidean distance from the avatar, and laptop pose."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "walk_to",
                    "description": (
                        "Plan an obstacle-free 2D A* path across the room's occupancy grid and walk the avatar "
                        "to a named object, 'laptop', or 'center'."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target_name": {
                                "type": "string",
                                "description": "Name or label of the room object (e.g. 'desk', 'couch', 'gaming_chair', 'laptop', 'center').",
                            }
                        },
                        "required": ["target_name"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_object",
                    "description": (
                        "Turn the avatar toward a room object, highlight it in 3D, and return its exact measured "
                        "dimensions (width x height x depth in meters), coordinates, and distance."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target_name": {
                                "type": "string",
                                "description": "Name or label of the room object to inspect.",
                            }
                        },
                        "required": ["target_name"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "open_laptop_and_browse",
                    "description": (
                        "Walk to the 3D Virtual Laptop using A* pathfinding, open its lid, type, and browse "
                        "either a live web search query or a public http(s) URL on the virtual laptop screen."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query_or_url": {
                                "type": "string",
                                "description": "A web search query (e.g. 'Intel RealSense D435i') or a public http(s) URL.",
                            },
                            "auto_zoom": {
                                "type": "boolean",
                                "description": "Optional override to zoom the 3D camera directly to the virtual laptop screen.",
                            },
                        },
                        "required": ["query_or_url"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "speak",
                    "description": "Speak aloud to the user with synchronized 3D avatar lip-sync and vocal glow.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": "Concise spoken message for the user.",
                            }
                        },
                        "required": ["text"],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def tool_descriptions_text(self) -> str:
        """Human/LLM-readable tool reference for JSON-schema fallback prompting."""
        return (
            "Available RoomTwin spatial tools:\n"
            "1. list_room_objects() -> Lists all scanned objects with real positions, dimensions, distances, and laptop_pose.\n"
            "2. walk_to(target_name: string) -> Plans a real 2D A* obstacle-avoiding path and walks the avatar to the target ('desk', 'couch', 'laptop', 'center', etc.).\n"
            "3. inspect_object(target_name: string) -> Turns to face the object, highlights it in 3D, and returns exact width x height x depth in meters and distance.\n"
            "4. open_laptop_and_browse(query_or_url: string, auto_zoom?: boolean) -> Walks to the virtual laptop, opens it, types, and searches DuckDuckGo or loads a public URL.\n"
            "5. speak(text: string) -> Speaks text aloud with avatar lip-sync."
        )

    def _resolve_target(
        self,
        target_name: str,
        scene: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Fuzzy/case-insensitive lookup of an object, 'laptop', or 'center' in `scene`."""
        norm = _normalize_name(target_name)
        floor_y = float(scene.get("floor_y", 0.0))
        objects = scene.get("objects") or []

        if norm in ("center", "room center", "middle", "origin", "center of room"):
            bounds = scene.get("bounds") or {}
            bmin = bounds.get("min")
            bmax = bounds.get("max")
            if isinstance(bmin, list) and isinstance(bmax, list) and len(bmin) >= 3 and len(bmax) >= 3:
                cx = round((float(bmin[0]) + float(bmax[0])) * 0.5, 3)
                cz = round((float(bmin[2]) + float(bmax[2])) * 0.5, 3)
            else:
                cx, cz = 0.0, 0.0
            return {
                "id": "room_center",
                "name": "center",
                "label": "center",
                "position": [cx, floor_y, cz],
                "dimensions": [0.5, 0.05, 0.5],
                "confidence": 1.0,
            }

        if norm in ("laptop", "virtual laptop", "computer", "notebook", "pc"):
            laptop_pose = scene.get("laptop_pose")
            existing_laptop = None
            for obj in objects:
                if _normalize_name(obj.get("name", "")) == "laptop" or _normalize_name(obj.get("label", "")) == "laptop":
                    existing_laptop = obj
                    break
            if isinstance(laptop_pose, dict) and isinstance(laptop_pose.get("position"), list) and len(laptop_pose["position"]) >= 3:
                lp = [float(v) for v in laptop_pose["position"][:3]]
                return {
                    "id": (existing_laptop or {}).get("id", "obj_laptop"),
                    "name": "laptop",
                    "label": "laptop",
                    "position": lp,
                    "dimensions": (existing_laptop or {}).get("dimensions", [0.36, 0.22, 0.25]),
                    "confidence": float((existing_laptop or {}).get("confidence", 1.0)),
                    "placed_on": laptop_pose.get("placed_on", "desk"),
                }
            if existing_laptop is not None:
                return existing_laptop

        if not norm:
            return None

        # 1. Exact normalized match on id, name, or label
        for obj in objects:
            candidates = (
                _normalize_name(obj.get("name", "")),
                _normalize_name(obj.get("label", "")),
                _normalize_name(obj.get("id", "")),
            )
            if norm in candidates:
                return obj

        # 2. Substring match (prefer shortest/most specific match)
        substring_matches: list[tuple[int, dict[str, Any]]] = []
        for obj in objects:
            for field in (obj.get("name", ""), obj.get("label", "")):
                fn = _normalize_name(field)
                if not fn:
                    continue
                if norm in fn or fn in norm:
                    substring_matches.append((abs(len(fn) - len(norm)), obj))
                    break
        if substring_matches:
            substring_matches.sort(key=lambda item: item[0])
            return substring_matches[0][1]

        # 3. Token overlap match (e.g. "sofa" -> "couch" alias, "monitor" -> "desk")
        synonyms = {
            "sofa": "couch",
            "settee": "couch",
            "television": "tv",
            "screen": "tv",
            "bookcase": "bookshelf",
            "shelf": "bookshelf",
            "plant": "potted plant",
            "lamp": "floor lamp",
            "workstation": "desk",
            "seat": "chair",
        }
        if norm in synonyms:
            return self._resolve_target(synonyms[norm], scene)

        # 4. Difflib fuzzy match
        key_to_obj: dict[str, dict[str, Any]] = {}
        for obj in objects:
            for field in (obj.get("name", ""), obj.get("label", "")):
                fn = _normalize_name(field)
                if fn and fn not in key_to_obj:
                    key_to_obj[fn] = obj

        close = difflib.get_close_matches(norm, list(key_to_obj.keys()), n=1, cutoff=0.55)
        if close:
            return key_to_obj[close[0]]

        return None

    async def execute(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        session_id: str = "default",
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Dispatch a tool invocation by name."""
        args = arguments if isinstance(arguments, dict) else {}
        tool_name = str(name or "").strip()

        if tool_name == "list_room_objects":
            return await self.list_room_objects(session_id=session_id, emit=emit)
        if tool_name == "walk_to":
            target = str(args.get("target_name") or args.get("target") or "").strip()
            return await self.walk_to(target, session_id=session_id, emit=emit)
        if tool_name == "inspect_object":
            target = str(args.get("target_name") or args.get("target") or "").strip()
            return await self.inspect_object(target, session_id=session_id, emit=emit)
        if tool_name == "open_laptop_and_browse":
            q = str(args.get("query_or_url") or args.get("query") or args.get("url") or "").strip()
            az = args.get("auto_zoom")
            auto_zoom_val = None if az is None else bool(az)
            return await self.open_laptop_and_browse(q, auto_zoom=auto_zoom_val, session_id=session_id, emit=emit)
        if tool_name == "speak":
            text = str(args.get("text") or args.get("message") or "").strip()
            return await self.speak(text, session_id=session_id, emit=emit)

        return {
            "ok": False,
            "code": "unknown_tool",
            "error": f"Unknown tool '{tool_name}'.",
        }

    async def list_room_objects(
        self,
        *,
        session_id: str = "default",
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Read active scan's objects and compute real Euclidean distances from the avatar."""
        scene = self.scanner.load_scene()
        if scene is None:
            return {
                "ok": False,
                "code": "no_active_scan",
                "error": "No active room scan loaded. Scan with RealSense D435i or load the Sample Studio Room first.",
                "objects": [],
                "laptop_pose": None,
            }

        pose = self.get_agent_pose(session_id)
        ax, ay, az = [float(v) for v in pose["position"][:3]]

        items: list[dict[str, Any]] = []
        for obj in scene.get("objects") or []:
            pos = [float(v) for v in (obj.get("position") or [0.0, 0.0, 0.0])[:3]]
            dims = [float(v) for v in (obj.get("dimensions") or [0.5, 0.5, 0.5])[:3]]
            dist = round(math.sqrt((pos[0] - ax) ** 2 + (pos[1] - ay) ** 2 + (pos[2] - az) ** 2), 3)
            items.append(
                {
                    "id": str(obj.get("id") or obj.get("name") or "object"),
                    "name": str(obj.get("name") or obj.get("label") or "object"),
                    "label": str(obj.get("label") or obj.get("name") or "object"),
                    "position": [round(v, 3) for v in pos],
                    "dimensions": [round(v, 3) for v in dims],
                    "distance_m": dist,
                    "confidence": round(float(obj.get("confidence", 1.0)), 3),
                }
            )

        items.sort(key=lambda item: item["distance_m"])
        names_preview = ", ".join(item["name"] for item in items[:8])
        return {
            "ok": True,
            "scan_id": scene["scan_id"],
            "scan_name": scene.get("name", scene["scan_id"]),
            "avatar_pose": pose,
            "laptop_pose": scene.get("laptop_pose"),
            "count": len(items),
            "objects": items,
            "summary": f"Found {len(items)} scanned objects in {scene.get('name', scene['scan_id'])}: {names_preview}.",
        }

    async def walk_to(
        self,
        target_name: str,
        *,
        session_id: str = "default",
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Navigate around obstacles using 2D A* pathfinding and update avatar pose."""
        scene = self.scanner.load_scene()
        if scene is None:
            return {
                "ok": False,
                "code": "no_active_scan",
                "error": "No active room scan loaded. Load a room scan before walking.",
            }

        target = self._resolve_target(target_name, scene)
        if target is None:
            available = [str(o.get("name", "")) for o in (scene.get("objects") or [])]
            return {
                "ok": False,
                "code": "object_not_found",
                "error": f"Could not find '{target_name}' in the active scan. Available: {', '.join(available)}.",
                "available_objects": available,
            }

        resolved_name = str(target.get("name") or target_name)
        target_pos = [float(v) for v in target["position"][:3]]
        pose = self.get_agent_pose(session_id)

        await _emit(emit, {"type": "state", "state": "planning_path"})

        occ = scene.get("occupancy_grid") or {}
        path_res = plan_path(pose["position"], target_pos, occ, standoff_m=0.55)
        if not path_res.get("ok"):
            return {
                "ok": False,
                "code": "path_not_found",
                "target": resolved_name,
                "error": path_res.get("error") or f"No obstacle-free path to '{resolved_name}'.",
            }

        waypoints = path_res["waypoints"]
        final_pos = list(path_res["snapped_goal"])
        distance_m = float(path_res["distance_m"])

        dx = target_pos[0] - final_pos[0]
        dz = target_pos[2] - final_pos[2]
        if math.hypot(dx, dz) > 1e-4:
            yaw = math.atan2(dx, dz)
        else:
            yaw = float(pose.get("yaw", 0.0))
        yaw = round(yaw, 4)

        await _emit(
            emit,
            {
                "type": "path_planned",
                "waypoints": waypoints,
                "distance_m": distance_m,
                "target": resolved_name,
                "yaw": yaw,
            },
        )
        await _emit(emit, {"type": "state", "state": "walking"})

        updated_pose = self.set_agent_pose(final_pos, yaw, session_id=session_id)
        await _emit(
            emit,
            {
                "type": "avatar_move",
                "position": updated_pose["position"],
                "yaw": updated_pose["yaw"],
                "target": resolved_name,
            },
        )

        return {
            "ok": True,
            "target": resolved_name,
            "object_id": str(target.get("id") or resolved_name),
            "waypoints": waypoints,
            "waypoint_count": len(waypoints),
            "distance_m": distance_m,
            "position": updated_pose["position"],
            "yaw": updated_pose["yaw"],
            "summary": (
                f"Walked {distance_m:.2f} m around obstacles to {resolved_name} "
                f"(final position: [{updated_pose['position'][0]:.2f}, {updated_pose['position'][2]:.2f}])."
            ),
        }

    async def inspect_object(
        self,
        target_name: str,
        *,
        session_id: str = "default",
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Face a target object, emit 3D highlight, and return real measured dimensions."""
        scene = self.scanner.load_scene()
        if scene is None:
            return {
                "ok": False,
                "code": "no_active_scan",
                "error": "No active room scan loaded. Load a room scan before inspecting objects.",
            }

        target = self._resolve_target(target_name, scene)
        if target is None:
            available = [str(o.get("name", "")) for o in (scene.get("objects") or [])]
            return {
                "ok": False,
                "code": "object_not_found",
                "error": f"Could not find '{target_name}' in the active scan. Available: {', '.join(available)}.",
                "available_objects": available,
            }

        pose = self.get_agent_pose(session_id)
        ax, ay, az = [float(v) for v in pose["position"][:3]]
        obj_pos = [round(float(v), 3) for v in target["position"][:3]]
        dims = [round(float(v), 3) for v in (target.get("dimensions") or [0.5, 0.5, 0.5])[:3]]

        dx = obj_pos[0] - ax
        dz = obj_pos[2] - az
        yaw = round(math.atan2(dx, dz), 4) if math.hypot(dx, dz) > 1e-4 else float(pose.get("yaw", 0.0))
        updated_pose = self.set_agent_pose(pose["position"], yaw, session_id=session_id)

        distance_m = round(math.sqrt((obj_pos[0] - ax) ** 2 + (obj_pos[1] - ay) ** 2 + (obj_pos[2] - az) ** 2), 3)
        obj_id = str(target.get("id") or target.get("name") or target_name)
        obj_name = str(target.get("name") or target_name)
        obj_label = str(target.get("label") or obj_name)

        await _emit(
            emit,
            {
                "type": "avatar_move",
                "position": updated_pose["position"],
                "yaw": updated_pose["yaw"],
                "target": obj_name,
            },
        )
        await _emit(emit, {"type": "state", "state": "inspecting"})
        await _emit(
            emit,
            {
                "type": "object_highlight",
                "object_id": obj_id,
                "name": obj_name,
                "label": obj_label,
                "dimensions": dims,
                "distance_m": distance_m,
                "position": obj_pos,
            },
        )

        w, h, d = dims[0], dims[1], dims[2]
        return {
            "ok": True,
            "object_id": obj_id,
            "name": obj_name,
            "label": obj_label,
            "dimensions": dims,
            "width_m": w,
            "height_m": h,
            "depth_m": d,
            "dimensions_formatted": f"{w:.2f}m × {h:.2f}m × {d:.2f}m (W×H×D)",
            "position": obj_pos,
            "distance_m": distance_m,
            "confidence": round(float(target.get("confidence", 1.0)), 3),
            "summary": (
                f"Inspected {obj_name} ({obj_label}): {w:.2f}m W × {h:.2f}m H × {d:.2f}m D "
                f"at [{obj_pos[0]:.2f}, {obj_pos[1]:.2f}, {obj_pos[2]:.2f}], distance {distance_m:.2f} m."
            ),
        }

    async def _fetch_public_url(self, url: str) -> dict[str, Any]:
        """Fetch a validated public URL with redirect-safe SSRF checking."""
        resolve_dns = self.transport is None
        current_url = validate_safe_public_url(url, resolve_dns=resolve_dns)

        async with httpx.AsyncClient(
            transport=self.transport,
            timeout=15.0,
            follow_redirects=False,
            headers=BROWSER_HEADERS,
        ) as client:
            resp: Optional[httpx.Response] = None
            for _ in range(6):
                resp = await client.get(current_url)
                if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                    next_url = urljoin(current_url, resp.headers["location"])
                    current_url = validate_safe_public_url(next_url, resolve_dns=resolve_dns)
                    continue
                break

            assert resp is not None
            resp.raise_for_status()
            embeddable = check_embeddable_headers(resp.headers)
            content_type = (resp.headers.get("content-type") or "").lower()
            raw_text = resp.text

        if "html" in content_type or "<html" in raw_text[:500].lower() or "<body" in raw_text[:1000].lower():
            title, summary = extract_readable_html(raw_text, max_chars=3000)
        else:
            title = urlparse(current_url).netloc or current_url
            summary = re.sub(r"\s+", " ", raw_text).strip()[:3000]

        if not title:
            title = urlparse(current_url).netloc or current_url

        return {
            "url": current_url,
            "title": title,
            "summary": summary or f"Loaded {current_url} (no readable text extracted).",
            "embeddable_hint": embeddable,
            "status_code": resp.status_code,
        }

    async def _search_duckduckgo(self, query: str) -> list[dict[str, str]]:
        """Query DuckDuckGo HTML (with Lite fallback) via httpx and return real results."""
        endpoints = (
            ("https://html.duckduckgo.com/html/", {"q": query}),
            ("https://lite.duckduckgo.com/lite/", {"q": query}),
        )
        last_error: Optional[Exception] = None

        async with httpx.AsyncClient(
            transport=self.transport,
            timeout=15.0,
            follow_redirects=True,
            headers=BROWSER_HEADERS,
        ) as client:
            for endpoint, params in endpoints:
                try:
                    resp = await client.get(endpoint, params=params)
                    resp.raise_for_status()
                    results = parse_duckduckgo_results(resp.text, max_results=8)
                    if results:
                        return results
                except Exception as exc:
                    last_error = exc
                    continue

        if last_error is not None:
            raise last_error
        return []

    async def open_laptop_and_browse(
        self,
        query_or_url: str,
        auto_zoom: Optional[bool] = None,
        *,
        session_id: str = "default",
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Walk to Virtual Laptop via A*, open it, type, and browse a URL or live web search."""
        raw_input = str(query_or_url or "").strip()
        if not raw_input:
            return {
                "ok": False,
                "code": "invalid_input",
                "error": "query_or_url must be a non-empty search query or http(s) URL.",
            }

        effective_auto_zoom = (
            bool(auto_zoom)
            if auto_zoom is not None
            else (bool(self.config_store.load().auto_zoom_laptop) if self.config_store is not None else True)
        )

        # 1. Walk to Virtual Laptop using real A* pathfinding if a scan is active
        walk_result: Optional[dict[str, Any]] = None
        scene = self.scanner.load_scene()
        if scene is not None:
            walk_result = await self.walk_to("laptop", session_id=session_id, emit=emit)

        # 2. Open laptop lid
        self.set_laptop_open(True, session_id=session_id)
        await _emit(emit, {"type": "state", "state": "opening_laptop"})
        await _emit(emit, {"type": "laptop_screen", "action": "open"})

        # 3. Typing -> Browsing
        await _emit(emit, {"type": "state", "state": "typing"})
        await _emit(emit, {"type": "state", "state": "browsing"})

        is_url = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+\-.]*://", raw_input))

        if is_url:
            try:
                page = await self._fetch_public_url(raw_input)
            except SSRFBlockedError as exc:
                err_msg = str(exc)
                await _emit(
                    emit,
                    {
                        "type": "laptop_screen",
                        "action": "browse",
                        "query": raw_input,
                        "url": "",
                        "title": "Blocked URL (SSRF Protection)",
                        "summary": err_msg,
                        "results": [],
                        "embeddable_hint": False,
                        "auto_zoom": effective_auto_zoom,
                    },
                )
                return {
                    "ok": False,
                    "code": "ssrf_blocked",
                    "error": err_msg,
                    "walk": walk_result,
                }
            except Exception as exc:
                err_msg = f"Failed to fetch URL '{raw_input}': {exc}"
                await _emit(
                    emit,
                    {
                        "type": "laptop_screen",
                        "action": "browse",
                        "query": raw_input,
                        "url": raw_input if raw_input.lower().startswith(("http://", "https://")) else "",
                        "title": "Page Load Failed",
                        "summary": err_msg,
                        "results": [],
                        "embeddable_hint": False,
                        "auto_zoom": effective_auto_zoom,
                    },
                )
                return {
                    "ok": False,
                    "code": "browse_failed",
                    "error": err_msg,
                    "walk": walk_result,
                }

            screen_event = {
                "type": "laptop_screen",
                "action": "browse",
                "query": raw_input,
                "url": page["url"],
                "title": page["title"],
                "summary": page["summary"],
                "results": [],
                "embeddable_hint": page["embeddable_hint"],
                "auto_zoom": effective_auto_zoom,
            }
            await _emit(emit, screen_event)

            return {
                "ok": True,
                "mode": "url",
                "query": raw_input,
                "url": page["url"],
                "title": page["title"],
                "summary": page["summary"],
                "results": [],
                "embeddable_hint": page["embeddable_hint"],
                "auto_zoom": effective_auto_zoom,
                "walk": walk_result,
            }

        # Live DuckDuckGo web search
        try:
            results = await self._search_duckduckgo(raw_input)
        except Exception as exc:
            err_msg = f"Web search failed for '{raw_input}' (offline or network error): {exc}"
            await _emit(
                emit,
                {
                    "type": "laptop_screen",
                    "action": "browse",
                    "query": raw_input,
                    "url": "",
                    "title": f"Search Failed: {raw_input}",
                    "summary": err_msg,
                    "results": [],
                    "embeddable_hint": False,
                    "auto_zoom": effective_auto_zoom,
                },
            )
            return {
                "ok": False,
                "code": "search_failed",
                "error": err_msg,
                "query": raw_input,
                "results": [],
                "walk": walk_result,
            }

        if results:
            summary_lines = [
                f"{idx + 1}. {item['title']} — {item['snippet'] or item['url']}"
                for idx, item in enumerate(results[:5])
            ]
            summary_text = "\n".join(summary_lines)
        else:
            summary_text = f"No live search results returned for '{raw_input}'."

        screen_event = {
            "type": "laptop_screen",
            "action": "browse",
            "query": raw_input,
            "url": "",
            "title": f"Search: {raw_input}",
            "summary": summary_text,
            "results": results,
            "embeddable_hint": False,
            "auto_zoom": effective_auto_zoom,
        }
        await _emit(emit, screen_event)

        return {
            "ok": True,
            "mode": "search",
            "query": raw_input,
            "url": "",
            "title": f"Search: {raw_input}",
            "summary": summary_text,
            "results": results,
            "result_count": len(results),
            "embeddable_hint": False,
            "auto_zoom": effective_auto_zoom,
            "walk": walk_result,
        }

    async def speak(
        self,
        text: str,
        *,
        session_id: str = "default",
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Emit speaking state and TTS payload for synchronized browser speech + lip-sync."""
        clean = str(text or "").strip()
        if not clean:
            return {"ok": False, "code": "empty_speech", "error": "Text to speak cannot be empty."}

        await _emit(emit, {"type": "state", "state": "talking"})
        await _emit(emit, {"type": "speak", "text": clean})
        return {
            "ok": True,
            "spoken": clean,
            "summary": clean,
        }
