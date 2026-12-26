"""FastAPI server, SessionEventHub (WebSocket + SSE), and REST API for RoomTwin Agent."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import re
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import httpx
from fastapi import Body, FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.agent import AgentOrchestrator, is_non_chat_model
from backend.config import PERSONA_CATALOG, PROVIDER_PRESETS, AppConfig, ConfigStore
from backend.memory import SessionMemory
from backend.scanner import RoomScanner
from backend.tools import RoomToolRegistry


class SessionEventHub:
    """Broadcasts live agent and scene events to simultaneous WebSocket and SSE subscribers."""

    def __init__(self) -> None:
        self._ws_clients: dict[str, set[WebSocket]] = {}
        self._sse_queues: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def connect_ws(self, session_id: str, websocket: WebSocket) -> None:
        sid = session_id or "default"
        self._ws_clients.setdefault(sid, set()).add(websocket)

    def disconnect_ws(self, session_id: str, websocket: WebSocket) -> None:
        sid = session_id or "default"
        clients = self._ws_clients.get(sid)
        if clients:
            clients.discard(websocket)
            if not clients:
                self._ws_clients.pop(sid, None)

    def subscribe_sse(self, session_id: str) -> asyncio.Queue[dict[str, Any]]:
        sid = session_id or "default"
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._sse_queues.setdefault(sid, set()).add(queue)
        return queue

    def unsubscribe_sse(self, session_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        sid = session_id or "default"
        queues = self._sse_queues.get(sid)
        if queues:
            queues.discard(queue)
            if not queues:
                self._sse_queues.pop(sid, None)

    async def emit(self, session_id: str, event: dict[str, Any]) -> None:
        """Send an event to every WebSocket and SSE listener subscribed to `session_id`."""
        sid = session_id or "default"
        dead_ws: list[WebSocket] = []
        for ws in list(self._ws_clients.get(sid, ())):
            try:
                await ws.send_json(event)
            except Exception:
                dead_ws.append(ws)
        for ws in dead_ws:
            self.disconnect_ws(sid, ws)

        for queue in list(self._sse_queues.get(sid, ())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                try:
                    queue.get_nowait()
                    queue.put_nowait(event)
                except Exception:
                    pass

    async def broadcast(self, event: dict[str, Any]) -> None:
        """Broadcast an event (e.g. scene_updated, laptop_moved) to all connected sessions."""
        all_sessions = set(self._ws_clients.keys()) | set(self._sse_queues.keys())
        for sid in all_sessions:
            await self.emit(sid, event)


def create_app(
    *,
    base_dir: Optional[Path] = None,
    config_store: Optional[ConfigStore] = None,
    memory: Optional[SessionMemory] = None,
    scanner: Optional[RoomScanner] = None,
    tools: Optional[RoomToolRegistry] = None,
    orchestrator: Optional[AgentOrchestrator] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> FastAPI:
    """Create and wire a testable FastAPI application for RoomTwin Agent."""
    root_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    static_dir = root_dir / "static"

    cfg_store = config_store or ConfigStore(root_dir / "config.json", env_path=root_dir / ".env")
    mem = memory or SessionMemory(root_dir / "data" / "sessions.db")
    room_scanner = scanner or RoomScanner(root_dir / "scans")
    tool_registry = tools or RoomToolRegistry(room_scanner, config_store=cfg_store, transport=transport)
    agent = orchestrator or AgentOrchestrator(cfg_store, mem, tool_registry, transport=transport)
    hub = SessionEventHub()

    app = FastAPI(title="RoomTwin Agent", version="1.0.0")
    app.state.config_store = cfg_store
    app.state.memory = mem
    app.state.scanner = room_scanner
    app.state.tools = tool_registry
    app.state.orchestrator = agent
    app.state.hub = hub
    app.state.bg_tasks: set[asyncio.Task[Any]] = set()

    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def serve_index() -> Any:
        index_file = static_dir / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        return JSONResponse({"ok": True, "service": "roomtwin-agent", "detail": "Frontend static/index.html not found."})

    # ---- Health & Configuration ----

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        cfg = cfg_store.load()
        return {
            "ok": True,
            "status": "healthy",
            "service": "roomtwin-agent",
            "active_scan_id": room_scanner.get_active_scan_id(),
            "demo_mode": cfg.demo_mode,
            "persona": cfg.persona,
            "provider_preset": cfg.provider_preset,
        }

    @app.get("/api/presets")
    async def api_presets() -> dict[str, Any]:
        return {
            "ok": True,
            "providers": PROVIDER_PRESETS,
            "personas": PERSONA_CATALOG,
        }

    def _merge_config_override(current: AppConfig, patch: Optional[dict[str, Any]]) -> AppConfig:
        if not isinstance(patch, dict) or not patch:
            return current
        merged = current.model_dump()
        clear_key = bool(patch.get("clear_api_key", False))
        allowed = set(AppConfig.model_fields.keys())
        for k, v in patch.items():
            if k == "clear_api_key" or k not in allowed:
                continue
            if k == "api_key":
                if clear_key:
                    merged["api_key"] = ""
                elif v is not None and str(v).strip():
                    merged["api_key"] = str(v).strip()
                continue
            if v is not None:
                merged[k] = v
        if clear_key:
            merged["api_key"] = ""
        return AppConfig.model_validate(merged)

    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        # STRICT: public_dict() NEVER exposes raw api_key
        return cfg_store.public_dict()

    @app.post("/api/config")
    async def api_update_config(patch: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        cfg_store.update(patch or {})
        pub = cfg_store.public_dict()
        return {"ok": True, "config": pub, **pub}

    @app.post("/api/config/test")
    async def api_test_config(patch: Optional[dict[str, Any]] = Body(default=None)) -> dict[str, Any]:
        override_cfg = _merge_config_override(cfg_store.load(), patch)
        return await agent.test_connection(override_config=override_cfg)

    @app.post("/api/config/models")
    async def api_config_models(patch: Optional[dict[str, Any]] = Body(default=None)) -> dict[str, Any]:
        override_cfg = _merge_config_override(cfg_store.load(), patch)
        return await agent.list_remote_models(override_config=override_cfg)

    # ---- Scanner & 3D Scene Endpoints ----

    @app.get("/api/scanner/status")
    async def api_scanner_status() -> dict[str, Any]:
        return room_scanner.get_camera_status()

    @app.get("/api/scans")
    async def api_list_scans() -> dict[str, Any]:
        return {
            "ok": True,
            "active_scan_id": room_scanner.get_active_scan_id(),
            "scans": room_scanner.list_scans(),
        }

    @app.get("/api/scene/current")
    async def api_scene_current() -> dict[str, Any]:
        scene = room_scanner.load_scene()
        if scene is None:
            return {
                "ok": False,
                "code": "no_active_scan",
                "scene": None,
                "message": "No active room scan loaded yet.",
            }
        return {
            "ok": True,
            "scene": scene,
            "avatar_pose": tool_registry.get_agent_pose("default"),
            **scene,
        }

    @app.post("/api/scanner/scan")
    async def api_scanner_scan(payload: Optional[dict[str, Any]] = Body(default=None)) -> Any:
        body = payload or {}
        scan_name = str(body.get("scan_name") or "room_scan")
        num_frames = int(body.get("num_frames") or 30)
        use_icp = bool(body.get("use_icp", True))

        result = await asyncio.to_thread(
            room_scanner.scan_realsense,
            scan_name=scan_name,
            num_frames=num_frames,
            use_icp=use_icp,
        )
        if not result.get("ok"):
            return JSONResponse(status_code=503, content=result)

        tool_registry.reset_poses()
        await hub.broadcast({"type": "scene_updated", "scan_id": result.get("scan_id")})
        return result

    @app.post("/api/scanner/sample")
    async def api_scanner_sample(payload: Optional[dict[str, Any]] = Body(default=None)) -> dict[str, Any]:
        body = payload or {}
        scan_name = str(body.get("scan_name") or "sample_studio")
        result = await asyncio.to_thread(room_scanner.generate_sample_room, scan_name=scan_name)
        if result.get("ok"):
            tool_registry.reset_poses()
            await hub.broadcast({"type": "scene_updated", "scan_id": result.get("scan_id")})
        return result

    @app.post("/api/scanner/upload")
    async def api_scanner_upload(payload: dict[str, Any] = Body(...)) -> Any:
        max_decoded_bytes = 30 * 1024 * 1024  # 30 MB decoded cap
        max_b64_chars = ((max_decoded_bytes + 2) // 3) * 4

        body = payload or {}
        filename = body.get("filename")
        content_b64 = body.get("content_b64")
        scan_name = body.get("scan_name")

        if not isinstance(filename, str) or not filename.strip():
            return JSONResponse(
                status_code=400,
                content={"ok": False, "code": "invalid_payload", "error": "filename must be a non-empty string."},
            )
        if not isinstance(content_b64, str) or not content_b64.strip():
            return JSONResponse(
                status_code=400,
                content={"ok": False, "code": "invalid_payload", "error": "content_b64 must be a non-empty base64 string."},
            )

        b64_str = content_b64.strip()
        if b64_str.startswith("data:") and ";base64," in b64_str:
            b64_str = b64_str.split(";base64,", 1)[1]
        b64_clean = re.sub(r"\s+", "", b64_str)

        if len(b64_clean) > max_b64_chars:
            return JSONResponse(
                status_code=413,
                content={
                    "ok": False,
                    "code": "file_too_large",
                    "error": f"Uploaded file exceeds the {max_decoded_bytes // (1024 * 1024)} MB size limit.",
                },
            )

        try:
            raw_bytes = base64.b64decode(b64_clean, validate=True)
        except (binascii.Error, ValueError) as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "code": "invalid_base64", "error": f"Failed to decode base64 file content: {exc}"},
            )

        if len(raw_bytes) > max_decoded_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "ok": False,
                    "code": "file_too_large",
                    "error": f"Uploaded file exceeds the {max_decoded_bytes // (1024 * 1024)} MB size limit.",
                },
            )

        resolved_scan_name = str(scan_name).strip() if isinstance(scan_name, str) and scan_name.strip() else None
        result = await asyncio.to_thread(
            room_scanner.import_point_cloud_file,
            filename=filename.strip(),
            raw_bytes=raw_bytes,
            scan_name=resolved_scan_name,
        )
        if not result.get("ok"):
            return JSONResponse(status_code=400, content=result)

        tool_registry.reset_poses()
        await hub.broadcast({"type": "scene_updated", "scan_id": result.get("scan_id")})
        return result

    @app.post("/api/scanner/ingest/start")
    async def api_scanner_ingest_start(payload: Optional[dict[str, Any]] = Body(default=None)) -> dict[str, Any]:
        body = payload or {}
        scan_name = str(body.get("scan_name") or "android_scan")
        return room_scanner.start_ingest_session(scan_name=scan_name)

    @app.post("/api/scanner/ingest/frame")
    async def api_scanner_ingest_frame(payload: dict[str, Any] = Body(...)) -> Any:
        body = payload or {}
        try:
            ingest_id = str(body.get("ingest_id") or "")
            raw_w = body.get("width", 0)
            raw_h = body.get("height", 0)
            if isinstance(raw_w, bool) or isinstance(raw_h, bool):
                raise ValueError("width and height must be integers.")
            width = int(raw_w)
            height = int(raw_h)
            fx = float(body.get("fx", 0.0))
            fy = float(body.get("fy", 0.0))
            cx = float(body.get("cx", 0.0))
            cy = float(body.get("cy", 0.0))
            depth_scale = float(body.get("depth_scale", 0.001))
            depth_u16_b64 = body.get("depth_u16_b64")
            rgb_b64 = body.get("rgb_b64")
            if not isinstance(depth_u16_b64, str) or not isinstance(rgb_b64, str):
                raise ValueError("depth_u16_b64 and rgb_b64 must be base64 strings.")
            pose_yaw_deg = float(body.get("pose_yaw_deg", 0.0))
            pose_pitch_deg = float(body.get("pose_pitch_deg", 0.0))
            pose_roll_deg = float(body.get("pose_roll_deg", 0.0))
            pose_xyz = body.get("pose_xyz")
        except (TypeError, ValueError) as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "code": "invalid_payload", "error": f"Invalid ingest frame payload: {exc}"},
            )

        result = await asyncio.to_thread(
            room_scanner.add_ingest_frame,
            ingest_id=ingest_id,
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            depth_scale=depth_scale,
            depth_u16_b64=depth_u16_b64,
            rgb_b64=rgb_b64,
            pose_yaw_deg=pose_yaw_deg,
            pose_pitch_deg=pose_pitch_deg,
            pose_roll_deg=pose_roll_deg,
            pose_xyz=pose_xyz,
        )
        if not result.get("ok"):
            status_code = 404 if result.get("code") == "unknown_ingest_session" else 400
            return JSONResponse(status_code=status_code, content=result)
        return result

    @app.post("/api/scanner/ingest/finish")
    async def api_scanner_ingest_finish(payload: dict[str, Any] = Body(...)) -> Any:
        body = payload or {}
        ingest_id = str(body.get("ingest_id") or "")
        result = await asyncio.to_thread(room_scanner.finish_ingest_session, ingest_id=ingest_id)
        if not result.get("ok"):
            status_code = 404 if result.get("code") == "unknown_ingest_session" else 400
            return JSONResponse(status_code=status_code, content=result)

        scan_id = str(result.get("scan_id") or "")
        tool_registry.reset_poses()
        await hub.broadcast({"type": "scene_updated", "scan_id": scan_id})

        # Auto-run AI Vision object detection asynchronously if a chat-capable BYOK key is configured
        cfg = cfg_store.load()
        if (
            scan_id
            and not cfg.demo_mode
            and cfg.mode == "openai_compatible"
            and bool(cfg.api_key)
            and bool(cfg.base_url)
            and bool(cfg.model_name)
            and not is_non_chat_model(cfg.model_name)
            and int(result.get("keyframe_count", 0)) > 0
        ):
            async def _auto_vision_task(target_scan_id: str, snapshot_cfg: AppConfig) -> None:
                try:
                    vis_res = await asyncio.wait_for(
                        room_scanner.detect_objects_with_vision(
                            scan_id=target_scan_id,
                            config=snapshot_cfg,
                            transport=transport,
                        ),
                        timeout=35.0,
                    )
                    if vis_res.get("ok") and vis_res.get("method") == "ai_vision":
                        tool_registry.reset_poses()
                        await hub.broadcast(
                            {
                                "type": "scene_updated",
                                "scan_id": target_scan_id,
                                "method": "ai_vision",
                            }
                        )
                except Exception:
                    # Graceful fallback: geometric 3D scene is already saved and active
                    return

            task = asyncio.create_task(_auto_vision_task(scan_id, cfg))
            app.state.bg_tasks.add(task)
            task.add_done_callback(app.state.bg_tasks.discard)
            result["vision_detection_queued"] = True

        return result

    @app.post("/api/scanner/redetect")
    async def api_scanner_redetect(payload: Optional[dict[str, Any]] = Body(default=None)) -> Any:
        body = payload or {}
        scan_id = str(body.get("scan_id") or room_scanner.get_active_scan_id() or "").strip()
        use_vision = bool(body.get("use_vision", True))

        if not scan_id:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "code": "no_active_scan", "error": "No active scan loaded to redetect."},
            )

        cfg = cfg_store.load()
        if use_vision:
            result = await room_scanner.detect_objects_with_vision(
                scan_id=scan_id,
                config=cfg,
                transport=transport,
            )
        else:
            result = await asyncio.to_thread(room_scanner.reconstruct_scan, scan_id)

        if not result.get("ok"):
            status_code = 404 if result.get("code") in ("scan_not_found", "no_active_scan") else 400
            return JSONResponse(status_code=status_code, content=result)

        tool_registry.reset_poses()
        await hub.broadcast(
            {
                "type": "scene_updated",
                "scan_id": result.get("scan_id"),
                "method": result.get("method"),
            }
        )
        return result

    @app.post("/api/scans/{scan_id}/activate")
    async def api_activate_scan(scan_id: str) -> Any:
        result = room_scanner.activate_scan(scan_id)
        if not result.get("ok"):
            return JSONResponse(status_code=404, content=result)
        tool_registry.reset_poses()
        await hub.broadcast({"type": "scene_updated", "scan_id": scan_id})
        return result

    @app.post("/api/scene/laptop")
    async def api_move_laptop(payload: dict[str, Any] = Body(...)) -> Any:
        position = payload.get("position")
        if not isinstance(position, list) or len(position) < 3:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "position must be a 3-element [x, y, z] list."},
            )
        yaw = float(payload.get("yaw", 0.0))
        placed_on = str(payload.get("placed_on") or "manual")
        scan_id = payload.get("scan_id")

        result = room_scanner.update_laptop_pose(
            position=[float(v) for v in position[:3]],
            yaw=yaw,
            placed_on=placed_on,
            scan_id=scan_id,
        )
        if not result.get("ok"):
            return JSONResponse(status_code=404, content=result)

        lp = result["laptop_pose"]
        await hub.broadcast(
            {
                "type": "laptop_moved",
                "position": lp["position"],
                "yaw": lp["yaw"],
                "placed_on": lp.get("placed_on", "manual"),
            }
        )
        return result

    # ---- Sessions & Chat ----

    @app.get("/api/sessions")
    async def api_list_sessions(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        return {"ok": True, "sessions": mem.list_sessions(limit=limit)}

    @app.get("/api/sessions/{session_id}/messages")
    async def api_session_messages(
        session_id: str,
        limit: int = Query(default=40, ge=1, le=500),
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "session_id": session_id,
            "messages": mem.get_messages(session_id, limit=limit),
        }

    @app.delete("/api/sessions/{session_id}")
    async def api_delete_session(session_id: str) -> dict[str, Any]:
        mem.clear_session(session_id)
        return {"ok": True, "session_id": session_id, "deleted": True}

    @app.post("/api/chat")
    async def api_chat(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        session_id = str(payload.get("session_id") or "default").strip() or "default"
        message = str(payload.get("message") or "").strip()

        async def _emit_to_hub(event: dict[str, Any]) -> None:
            await hub.emit(session_id, event)

        return await agent.run_turn(session_id, message, emit=_emit_to_hub)

    # ---- SSE & WebSocket Realtime Streams ----

    @app.get("/api/events")
    async def api_events(session_id: str = Query(default="default")) -> StreamingResponse:
        sid = session_id or "default"
        queue = hub.subscribe_sse(sid)

        async def event_stream() -> AsyncIterator[str]:
            try:
                yield f"data: {json.dumps({'type': 'connected', 'session_id': sid})}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield 'data: {"type":"heartbeat"}\n\n'
            except asyncio.CancelledError:
                return
            finally:
                hub.unsubscribe_sse(sid, queue)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket, session_id: str = Query(default="default")) -> None:
        sid = (session_id or "default").strip() or "default"
        await websocket.accept()
        hub.connect_ws(sid, websocket)
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "code": "invalid_json", "message": "Malformed JSON frame."})
                    continue

                if not isinstance(msg, dict):
                    continue

                msg_type = str(msg.get("type") or "").lower()
                if msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
                elif msg_type == "client_state":
                    pos = msg.get("position")
                    if isinstance(pos, list) and len(pos) >= 3:
                        tool_registry.set_agent_pose(
                            [float(v) for v in pos[:3]],
                            float(msg.get("yaw", 0.0)),
                            session_id=sid,
                        )
                    await websocket.send_json({"type": "client_state_ack", "ok": True})
                elif msg_type == "chat":
                    target_sid = str(msg.get("session_id") or sid).strip() or sid
                    text = str(msg.get("message") or "").strip()

                    async def _emit_ws(event: dict[str, Any]) -> None:
                        await hub.emit(target_sid, event)

                    await agent.run_turn(target_sid, text, emit=_emit_ws)
                else:
                    await websocket.send_json(
                        {"type": "error", "code": "unknown_frame", "message": f"Unsupported WS message type '{msg_type}'."}
                    )
        except WebSocketDisconnect:
            pass
        finally:
            hub.disconnect_ws(sid, websocket)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("ROOMTWIN_HOST", "127.0.0.1")
    port = int(os.environ.get("ROOMTWIN_PORT", "8090"))
    uvicorn.run(app, host=host, port=port)
