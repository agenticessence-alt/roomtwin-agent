"""Comprehensive automated test suite for RoomTwin Agent."""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import math
import os
import stat
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx
import numpy as np
from fastapi.testclient import TestClient

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.agent import AgentOrchestrator
from backend.config import ConfigStore, mask_api_key
from backend.memory import SessionMemory
from backend.pathfinding import find_nearest_free, grid_to_world, plan_path, world_to_grid
from backend.scanner import RoomScanner
from backend.server import create_app
from backend.tools import RoomToolRegistry, SSRFBlockedError, validate_safe_public_url


def _assert_path_obstacle_free(
    test_case: unittest.TestCase,
    waypoints: list[list[float]],
    occupancy_data: dict[str, Any],
) -> None:
    """Verify every waypoint and densely sampled intermediate point lies on a free grid cell."""
    grid = occupancy_data["grid"]
    res = float(occupancy_data["resolution"])
    test_case.assertGreaterEqual(len(waypoints), 1, "Expected at least one waypoint.")

    for wp in waypoints:
        c, r = world_to_grid(wp[0], wp[2], occupancy_data)
        test_case.assertEqual(
            grid[r][c],
            0,
            f"Waypoint {wp} mapped to obstacle cell ({c}, {r})",
        )

    # Sample along every segment between consecutive waypoints at res/4 intervals
    for i in range(len(waypoints) - 1):
        x0, _, z0 = waypoints[i]
        x1, _, z1 = waypoints[i + 1]
        seg_len = math.hypot(x1 - x0, z1 - z0)
        steps = max(2, int(math.ceil(seg_len / max(res * 0.25, 0.02))))
        for s in range(steps + 1):
            t = s / steps
            px = x0 + (x1 - x0) * t
            pz = z0 + (z1 - z0) * t
            c, r = world_to_grid(px, pz, occupancy_data)
            test_case.assertEqual(
                grid[r][c],
                0,
                f"Segment point ({px:.3f}, {pz:.3f}) between {waypoints[i]} and {waypoints[i+1]} crossed obstacle cell ({c}, {r})",
            )


class TestConfigStore(unittest.TestCase):
    """Tests for ConfigStore persistence, 0600 permissions, env fallback, and strict key masking."""

    def test_persistence_permissions_preserve_and_masking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            store = ConfigStore(cfg_path, env_path=Path(tmp) / ".env")

            dummy_secret = "roomtwin-unit-secret-9876"
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ROOMTWIN_API_KEY", None)
                os.environ.pop("OPENAI_API_KEY", None)

                updated = store.update(
                    {
                        "mode": "openai_compatible",
                        "base_url": "https://api.example.invalid/v1",
                        "api_key": dummy_secret,
                        "model_name": "gpt-test",
                        "max_steps": 99,  # should clamp to 15
                        "demo_mode": False,
                        "auto_zoom_laptop": False,
                    }
                )
                self.assertEqual(updated.api_key, dummy_secret)
                self.assertEqual(updated.max_steps, 15)
                self.assertFalse(updated.auto_zoom_laptop)

                # Verify 0600 permissions on Linux
                if os.name == "posix":
                    mode = stat.S_IMODE(cfg_path.stat().st_mode)
                    self.assertEqual(mode, 0o600, f"Expected 0600 permissions, got {oct(mode)}")

                # Verify persistence across a fresh ConfigStore instance
                reloaded_store = ConfigStore(cfg_path, env_path=Path(tmp) / ".env")
                reloaded = reloaded_store.load()
                self.assertEqual(reloaded.api_key, dummy_secret)
                self.assertEqual(reloaded.model_name, "gpt-test")
                self.assertEqual(reloaded.max_steps, 15)

                # Blank api_key patch must preserve existing secret
                preserved = reloaded_store.update({"api_key": "", "max_steps": 0})
                self.assertEqual(preserved.api_key, dummy_secret)
                self.assertEqual(preserved.max_steps, 1)  # clamped to min 1

                # Strict masking: public_dict NEVER contains raw api_key
                pub = reloaded_store.public_dict()
                self.assertNotIn("api_key", pub)
                self.assertTrue(pub["api_key_set"])
                self.assertEqual(pub["api_key_masked"], mask_api_key(dummy_secret))
                self.assertNotIn(dummy_secret, json.dumps(pub))

                # clear_api_key=True clears stored secret
                cleared = reloaded_store.update({"clear_api_key": True})
                self.assertEqual(cleared.api_key, "")
                pub_cleared = reloaded_store.public_dict()
                self.assertFalse(pub_cleared["api_key_set"])
                self.assertEqual(pub_cleared["api_key_masked"], "")

    def test_env_and_dotenv_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            env_path = Path(tmp) / ".env"
            dotenv_secret = "dotenv-fallback-key-4321"
            env_path.write_text(f"ROOMTWIN_API_KEY={dotenv_secret}\nROOMTWIN_MODEL_NAME=env-model\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ROOMTWIN_API_KEY", None)
                os.environ.pop("OPENAI_API_KEY", None)
                os.environ.pop("ROOMTWIN_MODEL_NAME", None)

                store = ConfigStore(cfg_path, env_path=env_path)
                loaded = store.load()
                self.assertEqual(loaded.api_key, dotenv_secret)
                self.assertEqual(loaded.model_name, "env-model")
                pub = store.public_dict()
                self.assertNotIn(dotenv_secret, json.dumps(pub))
                self.assertTrue(pub["api_key_set"])
                self.assertTrue(pub["api_key_masked"].endswith("4321"))

            # OS env overrides .env file
            os_secret = "os-env-override-7777"
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": os_secret}, clear=False):
                os.environ.pop("ROOMTWIN_API_KEY", None)
                store2 = ConfigStore(cfg_path, env_path=Path(tmp) / "missing.env")
                loaded2 = store2.load()
                self.assertEqual(loaded2.api_key, os_secret)


class TestSessionMemory(unittest.TestCase):
    """Tests for SQLite SessionMemory persistence and zero ResourceWarnings."""

    def test_persistence_crud_and_zero_resource_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "data" / "sessions.db"
            mem = SessionMemory(db_path)

            sess = mem.ensure_session("sess-1", title="Studio Tour")
            self.assertEqual(sess["session_id"], "sess-1")
            self.assertEqual(sess["title"], "Studio Tour")

            id1 = mem.append_message("sess-1", "user", "Walk to the desk")
            id2 = mem.append_message(
                "sess-1",
                "assistant",
                "",
                tool_calls=[{"id": "tc_1", "type": "function", "function": {"name": "walk_to", "arguments": '{"target_name":"desk"}'}}],
            )
            id3 = mem.append_message(
                "sess-1",
                "tool",
                '{"ok": true}',
                tool_call_id="tc_1",
                name="walk_to",
            )
            id4 = mem.append_message("sess-1", "assistant", "I walked to the desk.")
            self.assertLess(id1, id2)
            self.assertLess(id2, id3)
            self.assertLess(id3, id4)

            # Re-open from disk to prove durability
            mem2 = SessionMemory(db_path)
            msgs = mem2.get_messages("sess-1", limit=10)
            self.assertEqual(len(msgs), 4)
            self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "assistant"])
            self.assertEqual(msgs[1]["tool_calls"][0]["id"], "tc_1")
            self.assertEqual(msgs[2]["tool_call_id"], "tc_1")
            self.assertEqual(msgs[2]["name"], "walk_to")

            limited = mem2.get_messages("sess-1", limit=2)
            self.assertEqual(len(limited), 2)
            self.assertEqual(limited[-1]["content"], "I walked to the desk.")

            sessions = mem2.list_sessions()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["message_count"], 4)

            mem2.clear_session("sess-1")
            self.assertEqual(mem2.get_messages("sess-1"), [])
            self.assertEqual(mem2.list_sessions(), [])

            # Force GC to surface any unclosed sqlite3.Connection under -W error::ResourceWarning
            del mem, mem2
            gc.collect()


class TestRoomScanner(unittest.TestCase):
    """Tests for RoomScanner camera status, fail-loud hardware scan, sample room artifacts, and laptop placement."""

    def test_camera_status_and_fail_loud_when_d435i_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scanner = RoomScanner(Path(tmp) / "scans")

            with mock.patch("backend.scanner.rs", None):
                status = scanner.get_camera_status()
                self.assertIsInstance(status, dict)
                for key in (
                    "pyrealsense2_installed",
                    "open3d_installed",
                    "ultralytics_installed",
                    "d435i_connected",
                    "device_name",
                    "serial",
                    "detail",
                ):
                    self.assertIn(key, status)
                self.assertFalse(status["pyrealsense2_installed"])
                self.assertFalse(status["d435i_connected"])
                self.assertTrue(status["detail"])

                scan_res = scanner.scan_realsense("hardware_test")
                self.assertFalse(scan_res["ok"])
                self.assertEqual(scan_res["code"], "camera_not_detected")
                # Must NEVER silently fabricate a scan on disk
                self.assertEqual(scanner.list_scans(), [])

    def test_generate_sample_room_artifacts_scans_and_laptop_pose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scans_dir = Path(tmp) / "scans"
            scanner = RoomScanner(scans_dir)

            res = scanner.generate_sample_room("sample_studio")
            self.assertTrue(res["ok"])
            scan_id = res["scan_id"]
            scan_dir = scans_dir / scan_id

            ply_path = scan_dir / "scene.ply"
            glb_path = scan_dir / "scene.glb"
            objects_path = scan_dir / "scene_objects.json"
            occ_path = scan_dir / "occupancy_grid.json"
            points_path = scan_dir / "scene_points.json"

            for artifact in (ply_path, glb_path, objects_path, occ_path, points_path):
                self.assertTrue(artifact.is_file(), f"Missing artifact: {artifact}")
                self.assertGreater(artifact.stat().st_size, 0)

            # Validate ASCII PLY header and vertex count
            ply_lines = ply_path.read_text(encoding="ascii").splitlines()
            self.assertEqual(ply_lines[0], "ply")
            self.assertIn("format ascii 1.0", ply_lines[:5])
            vertex_line = next((ln for ln in ply_lines[:15] if ln.startswith("element vertex ")), None)
            self.assertIsNotNone(vertex_line)
            declared_vertices = int(vertex_line.split()[-1])
            self.assertGreater(declared_vertices, 5000)
            end_header_idx = ply_lines.index("end_header")
            actual_vertices = len(ply_lines) - (end_header_idx + 1)
            self.assertEqual(actual_vertices, declared_vertices)

            # Validate binary glTF 2.0 (.glb) header & chunks
            glb_bytes = glb_path.read_bytes()
            magic, version, total_len = struct.unpack("<4sII", glb_bytes[:12])
            self.assertEqual(magic, b"glTF")
            self.assertEqual(version, 2)
            self.assertEqual(total_len, len(glb_bytes))
            json_chunk_len, json_chunk_type = struct.unpack("<II", glb_bytes[12:20])
            self.assertEqual(json_chunk_type, 0x4E4F534A)
            gltf_doc = json.loads(glb_bytes[20 : 20 + json_chunk_len].decode("utf-8"))
            self.assertEqual(gltf_doc["asset"]["version"], "2.0")
            self.assertEqual(gltf_doc["meshes"][0]["primitives"][0]["mode"], 0)

            # Validate JSON artifacts
            objs_meta = json.loads(objects_path.read_text(encoding="utf-8"))
            obj_names = {o["name"] for o in objs_meta["objects"]}
            self.assertTrue({"desk", "laptop", "couch", "coffee_table", "gaming_chair"}.issubset(obj_names))

            occ_data = json.loads(occ_path.read_text(encoding="utf-8"))
            self.assertEqual(len(occ_data["grid"]), occ_data["height"])
            self.assertEqual(len(occ_data["grid"][0]), occ_data["width"])

            pts_data = json.loads(points_path.read_text(encoding="utf-8"))
            self.assertEqual(len(pts_data["positions"]), pts_data["count"] * 3)
            self.assertEqual(len(pts_data["colors"]), pts_data["count"] * 3)

            # Second scan -> list_scans() & activate_scan()
            res2 = scanner.generate_sample_room("studio_alt")
            self.assertTrue(res2["ok"])
            self.assertEqual(scanner.get_active_scan_id(), res2["scan_id"])
            scans = scanner.list_scans()
            self.assertEqual(len(scans), 2)

            act = scanner.activate_scan(scan_id)
            self.assertTrue(act["ok"])
            self.assertEqual(scanner.get_active_scan_id(), scan_id)

            bad_act = scanner.activate_scan("nonexistent_scan")
            self.assertFalse(bad_act["ok"])

            # Manual laptop placement persistence
            moved = scanner.update_laptop_pose([1.15, 0.45, 0.0], yaw=1.25, placed_on="coffee_table")
            self.assertTrue(moved["ok"])
            reloaded_scene = scanner.load_scene()
            self.assertIsNotNone(reloaded_scene)
            self.assertEqual(reloaded_scene["laptop_pose"]["position"], [1.15, 0.45, 0.0])
            self.assertEqual(reloaded_scene["laptop_pose"]["yaw"], 1.25)
            self.assertEqual(reloaded_scene["laptop_pose"]["placed_on"], "coffee_table")
            laptop_obj = next(o for o in reloaded_scene["objects"] if o["name"] == "laptop")
            self.assertAlmostEqual(laptop_obj["position"][0], 1.15, places=3)
            self.assertAlmostEqual(laptop_obj["position"][2], 0.0, places=3)


class TestPathfinding(unittest.TestCase):
    """Tests for 2D A* obstacle avoidance, corner-cutting prevention, and standoff snapping."""

    def test_sample_room_detour_and_furniture_standoff_snapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scanner = RoomScanner(Path(tmp) / "scans")
            scene = scanner.generate_sample_room("sample_studio")["scene"]
            occ = scene["occupancy_grid"]
            grid = occ["grid"]

            # 1. Path across coffee_table must detour AROUND it, never through obstacle cells
            start = [1.15, 0.0, 0.85]
            goal = [1.15, 0.0, -0.95]
            straight_dist = math.hypot(goal[0] - start[0], goal[2] - start[2])
            res = plan_path(start, goal, occ)
            self.assertTrue(res["ok"], f"Path failed: {res}")
            self.assertGreater(res["distance_m"], straight_dist + 0.15, "Path should detour around coffee table")
            _assert_path_obstacle_free(self, res["waypoints"], occ)

            # 2. Targeting furniture objects whose centers are inside obstacle cells snaps to walkable standoff
            avatar_start = scene["default_avatar_pose"]["position"]
            for target_name in ("desk", "couch", "coffee_table", "bookshelf"):
                obj = next(o for o in scene["objects"] if o["name"] == target_name)
                gc, gr = world_to_grid(obj["position"][0], obj["position"][2], occ)
                self.assertEqual(grid[gr][gc], 1, f"Expected {target_name} center to be an obstacle cell")

                p = plan_path(avatar_start, obj["position"], occ, standoff_m=0.55)
                self.assertTrue(p["ok"], f"Failed planning path to {target_name}: {p}")
                _assert_path_obstacle_free(self, p["waypoints"], occ)

                sc, sr = world_to_grid(p["snapped_goal"][0], p["snapped_goal"][2], occ)
                self.assertEqual(grid[sr][sc], 0, f"Snapped goal for {target_name} must be free")
                self.assertAlmostEqual(p["snapped_goal"][1], occ["floor_y"], places=4)

    def test_diagonal_corner_cutting_prevented(self) -> None:
        # 5x5 grid with diagonal barrier blocking (1,1)->(2,2) corner cut
        grid = [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        occ = {
            "resolution": 0.5,
            "origin_x": 0.0,
            "origin_z": 0.0,
            "width": 5,
            "height": 5,
            "floor_y": 0.0,
            "grid": grid,
        }
        sx, sz = grid_to_world(1, 1, occ)
        gx, gz = grid_to_world(2, 2, occ)
        res = plan_path([sx, 0.0, sz], [gx, 0.0, gz], occ)
        self.assertTrue(res["ok"])
        # Direct diagonal would be sqrt(2)*0.5 ~= 0.707m; going around must be strictly longer
        self.assertGreater(res["distance_m"], 1.2)
        _assert_path_obstacle_free(self, res["waypoints"], occ)
        self.assertIsNotNone(find_nearest_free(2, 1, grid))


class TestRoomToolRegistry(unittest.IsolatedAsyncioTestCase):
    """Tests for all 5 RoomToolRegistry spatial & virtual laptop tools + SSRF guard."""

    async def test_spatial_tools_and_virtual_laptop_with_ssrf_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json")
            scanner = RoomScanner(root / "scans")

            def mock_web_handler(request: httpx.Request) -> httpx.Response:
                url_str = str(request.url)
                if "duckduckgo.com" in url_str:
                    html_body = """
                    <html><body>
                      <div class="result">
                        <a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.realsenseai.com%2Fd435i">Intel RealSense D435i Specs</a>
                        <a class="result__snippet">Active stereo depth camera with integrated IMU.</a>
                      </div>
                      <div class="result">
                        <a class="result__a" href="https://www.open3d.org/docs/">Open3D Documentation</a>
                        <div class="result__snippet">Modern library for 3D data processing and ICP registration.</div>
                      </div>
                    </body></html>
                    """
                    return httpx.Response(200, text=html_body, headers={"content-type": "text/html"})

                if "blocked-frame.example" in url_str:
                    return httpx.Response(
                        200,
                        text="<html><head><title>Blocked Embed Page</title><style>body{color:red}</style></head>"
                        "<body><h1>Depth Camera Notes</h1><p>Useful technical details.</p><script>alert(1)</script></body></html>",
                        headers={
                            "content-type": "text/html; charset=utf-8",
                            "X-Frame-Options": "DENY",
                        },
                    )

                if "embeddable.example" in url_str:
                    return httpx.Response(
                        200,
                        text="<html><head><title>Embeddable Page</title></head><body><p>Hello from public page.</p></body></html>",
                        headers={"content-type": "text/html"},
                    )

                return httpx.Response(404, text="Not found")

            transport = httpx.MockTransport(mock_web_handler)
            tools = RoomToolRegistry(scanner, config_store=cfg_store, transport=transport)

            # Before any scan is loaded, list_room_objects fails cleanly
            empty_res = await tools.list_room_objects()
            self.assertFalse(empty_res["ok"])
            self.assertEqual(empty_res["code"], "no_active_scan")

            # Generate sample room
            scene = scanner.generate_sample_room("sample_studio")["scene"]
            occ = scene["occupancy_grid"]

            # 1. list_room_objects()
            listed = await tools.list_room_objects()
            self.assertTrue(listed["ok"])
            self.assertGreaterEqual(listed["count"], 8)
            self.assertIsNotNone(listed["laptop_pose"])
            self.assertTrue(all("distance_m" in o for o in listed["objects"]))

            # 2. walk_to("desk")
            walk_events: list[dict[str, Any]] = []
            walk_res = await tools.walk_to("desk", session_id="s1", emit=walk_events.append)
            self.assertTrue(walk_res["ok"])
            self.assertEqual(walk_res["target"], "desk")
            self.assertGreater(walk_res["distance_m"], 0.5)
            _assert_path_obstacle_free(self, walk_res["waypoints"], occ)
            self.assertEqual(tools.get_agent_pose("s1")["position"], walk_res["position"])
            walk_types = [e["type"] for e in walk_events]
            self.assertIn("path_planned", walk_types)
            self.assertIn("avatar_move", walk_types)
            walk_states = [e["state"] for e in walk_events if e["type"] == "state"]
            self.assertEqual(walk_states, ["planning_path", "walking"])

            # 3. inspect_object("couch")
            insp_events: list[dict[str, Any]] = []
            insp_res = await tools.inspect_object("couch", session_id="s1", emit=insp_events.append)
            self.assertTrue(insp_res["ok"])
            self.assertEqual(insp_res["name"], "couch")
            self.assertEqual(insp_res["dimensions"], [1.9, 0.88, 0.9])
            self.assertGreater(insp_res["distance_m"], 0.0)
            self.assertTrue(any(e["type"] == "object_highlight" and e["name"] == "couch" for e in insp_events))
            self.assertTrue(any(e["type"] == "state" and e["state"] == "inspecting" for e in insp_events))

            # 4a. open_laptop_and_browse (mocked search)
            search_events: list[dict[str, Any]] = []
            search_res = await tools.open_laptop_and_browse(
                "Intel RealSense D435i",
                session_id="s1",
                emit=search_events.append,
            )
            self.assertTrue(search_res["ok"])
            self.assertEqual(search_res["mode"], "search")
            self.assertEqual(len(search_res["results"]), 2)
            self.assertEqual(search_res["results"][0]["url"], "https://docs.realsenseai.com/d435i")
            self.assertTrue(tools.is_laptop_open("s1"))
            search_states = [e["state"] for e in search_events if e["type"] == "state"]
            for expected_state in ("planning_path", "walking", "opening_laptop", "typing", "browsing"):
                self.assertIn(expected_state, search_states)
            self.assertTrue(any(e["type"] == "laptop_screen" and e["action"] == "open" for e in search_events))
            self.assertTrue(any(e["type"] == "laptop_screen" and e["action"] == "browse" for e in search_events))

            # 4b. open_laptop_and_browse (mocked public URL with X-Frame-Options: DENY)
            page_res = await tools.open_laptop_and_browse(
                "https://blocked-frame.example/notes",
                auto_zoom=False,
                session_id="s1",
            )
            self.assertTrue(page_res["ok"])
            self.assertEqual(page_res["title"], "Blocked Embed Page")
            self.assertFalse(page_res["embeddable_hint"])
            self.assertFalse(page_res["auto_zoom"])
            self.assertIn("Useful technical details.", page_res["summary"])
            self.assertNotIn("alert(1)", page_res["summary"])

            # 4c. open_laptop_and_browse (embeddable URL)
            embed_res = await tools.open_laptop_and_browse("https://embeddable.example/ok", session_id="s1")
            self.assertTrue(embed_res["ok"])
            self.assertTrue(embed_res["embeddable_hint"])

            # 4d. SSRF rejection on loopback, private, link-local, and non-http schemes
            for forbidden_url in (
                "http://127.0.0.1:8090/api/config",
                "http://localhost:11434/v1/models",
                "http://[::1]/admin",
                "http://10.0.0.1/internal",
                "http://192.168.1.50/router",
                "http://169.254.169.254/latest/meta-data/",
                "file:///etc/passwd",
            ):
                with self.assertRaises(SSRFBlockedError):
                    validate_safe_public_url(forbidden_url, resolve_dns=False)
                blocked_res = await tools.open_laptop_and_browse(forbidden_url, session_id="s1")
                self.assertFalse(blocked_res["ok"], f"Expected SSRF block for {forbidden_url}")
                self.assertEqual(blocked_res["code"], "ssrf_blocked")

            # 5. speak()
            speak_events: list[dict[str, Any]] = []
            speak_res = await tools.speak("Welcome to RoomTwin.", session_id="s1", emit=speak_events.append)
            self.assertTrue(speak_res["ok"])
            self.assertIn({"type": "state", "state": "talking"}, speak_events)
            self.assertIn({"type": "speak", "text": "Welcome to RoomTwin."}, speak_events)


class TestAgentOrchestrator(unittest.IsolatedAsyncioTestCase):
    """Tests for fail-loud mode, explicit demo mode, OpenAI native + fallback, Agent Zero, and Hermes."""

    def _make_stack(
        self,
        tmp: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> tuple[ConfigStore, SessionMemory, RoomScanner, RoomToolRegistry, AgentOrchestrator]:
        root = Path(tmp)
        cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
        memory = SessionMemory(root / "data" / "sessions.db")
        scanner = RoomScanner(root / "scans")
        scanner.generate_sample_room("sample_studio")
        tools = RoomToolRegistry(scanner, config_store=cfg_store, transport=transport)
        agent = AgentOrchestrator(cfg_store, memory, tools, transport=transport)
        return cfg_store, memory, scanner, tools, agent

    async def test_fail_loud_when_demo_mode_false(self) -> None:
        def failing_transport(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_store, _, _, _, agent = self._make_stack(tmp, httpx.MockTransport(failing_transport))
            cfg_store.update({"mode": "openai_compatible", "base_url": "http://127.0.0.1:11434/v1", "demo_mode": False})

            events: list[dict[str, Any]] = []
            res = await agent.run_turn("fail-1", "Walk to the desk", emit=events.append)
            self.assertFalse(res["ok"])
            self.assertEqual(res["code"], "llm_unreachable")
            self.assertTrue(any(e["type"] == "error" and e["code"] == "llm_unreachable" for e in events))
            self.assertEqual(events[-1], {"type": "state", "state": "idle"})
            self.assertFalse(any(e["type"] == "assistant_reply" for e in events))

            # Remote endpoint without API key must also fail loudly
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ROOMTWIN_API_KEY", None)
                os.environ.pop("OPENAI_API_KEY", None)
                cfg_store.update(
                    {
                        "mode": "openai_compatible",
                        "base_url": "https://api.example.invalid/v1",
                        "clear_api_key": True,
                        "demo_mode": False,
                    }
                )
                res_nokey = await agent.run_turn("fail-2", "Hello")
                self.assertFalse(res_nokey["ok"])
                self.assertEqual(res_nokey["code"], "llm_unreachable")

    async def test_demo_mode_emits_all_real_states_and_runs_tools(self) -> None:
        def ddg_transport(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text='<a class="result__a" href="https://example.org/demo">Demo Result</a>'
                '<a class="result__snippet">Sample snippet text.</a>',
                headers={"content-type": "text/html"},
            )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_store, _, _, _, agent = self._make_stack(tmp, httpx.MockTransport(ddg_transport))
            cfg_store.update({"demo_mode": True})

            all_states: list[str] = []
            events1: list[dict[str, Any]] = []
            r1 = await agent.run_turn("demo-1", "Walk to the couch and inspect it", emit=events1.append)
            self.assertTrue(r1["ok"])
            self.assertTrue(r1["demo_mode"])
            tool_names1 = [t["tool"] for t in r1["tool_calls"]]
            self.assertEqual(tool_names1, ["walk_to", "inspect_object", "speak"])
            all_states.extend(e["state"] for e in events1 if e["type"] == "state")

            events2: list[dict[str, Any]] = []
            r2 = await agent.run_turn(
                "demo-1",
                "Open the laptop and search spatial computing",
                emit=events2.append,
            )
            self.assertTrue(r2["ok"])
            tool_names2 = [t["tool"] for t in r2["tool_calls"]]
            self.assertEqual(tool_names2, ["open_laptop_and_browse", "speak"])
            all_states.extend(e["state"] for e in events2 if e["type"] == "state")

            required_states = {
                "thinking",
                "planning_path",
                "walking",
                "inspecting",
                "opening_laptop",
                "typing",
                "browsing",
                "talking",
                "idle",
            }
            self.assertTrue(
                required_states.issubset(set(all_states)),
                f"Missing animation states: {required_states - set(all_states)}",
            )

    async def test_openai_compatible_native_tool_calling(self) -> None:
        call_count = {"n": 0}

        def native_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "llama3.2"}]})
            body = json.loads(request.content.decode("utf-8"))
            # Lightweight 1-token chat probe from test_connection()
            if body.get("max_tokens") == 1 and "tools" not in body:
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]},
                )
            self.assertIn("tools", body)
            call_count["n"] += 1
            if call_count["n"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_walk_1",
                                            "type": "function",
                                            "function": {
                                                "name": "walk_to",
                                                "arguments": json.dumps({"target_name": "desk"}),
                                            },
                                        },
                                        {
                                            "id": "call_insp_2",
                                            "type": "function",
                                            "function": {
                                                "name": "inspect_object",
                                                "arguments": json.dumps({"target_name": "desk"}),
                                            },
                                        },
                                    ],
                                }
                            }
                        ]
                    },
                )
            # Second turn should include tool results in messages
            roles = [m["role"] for m in body["messages"]]
            self.assertIn("tool", roles)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "I walked to your desk and confirmed it measures 1.90m by 0.76m by 0.80m.",
                            }
                        }
                    ]
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_store, memory, _, _, agent = self._make_stack(tmp, httpx.MockTransport(native_handler))
            cfg_store.update({"mode": "openai_compatible", "base_url": "http://127.0.0.1:11434/v1", "demo_mode": False})

            conn = await agent.test_connection()
            self.assertTrue(conn["ok"])

            res = await agent.run_turn("native-1", "Check the desk dimensions")
            self.assertTrue(res["ok"])
            self.assertFalse(res.get("used_json_fallback"))
            self.assertEqual([t["tool"] for t in res["tool_calls"]], ["walk_to", "inspect_object"])
            self.assertIn("1.90m", res["reply"])
            stored = memory.get_messages("native-1")
            self.assertGreaterEqual(len(stored), 4)

    async def test_openai_compatible_400_json_schema_fallback(self) -> None:
        step_counter = {"fallback_calls": 0}

        def fallback_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if "tools" in body:
                return httpx.Response(400, json={"error": "tools parameter unsupported by this model"})

            step_counter["fallback_calls"] += 1
            if step_counter["fallback_calls"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '{"tool": "list_room_objects", "arguments": {}}',
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"final_answer": "Fallback succeeded: 9 objects detected."}',
                            }
                        }
                    ]
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_store, _, _, _, agent = self._make_stack(tmp, httpx.MockTransport(fallback_handler))
            cfg_store.update({"mode": "openai_compatible", "base_url": "http://127.0.0.1:11434/v1", "demo_mode": False})

            res = await agent.run_turn("fb-1", "List what is in the room")
            self.assertTrue(res["ok"])
            self.assertTrue(res["used_json_fallback"])
            self.assertEqual([t["tool"] for t in res["tool_calls"]], ["list_room_objects"])
            self.assertIn("Fallback succeeded", res["reply"])

    async def test_agent_zero_and_hermes_modes(self) -> None:
        az_calls = {"n": 0}
        hermes_calls = {"n": 0}

        def gateway_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/az/webhook":
                az_calls["n"] += 1
                if az_calls["n"] == 1:
                    return httpx.Response(200, json={"tool": "inspect_object", "arguments": {"target_name": "couch"}})
                return httpx.Response(200, json={"response": "Agent Zero inspected the couch."})

            if request.url.path == "/hermes/chat":
                hermes_calls["n"] += 1
                if hermes_calls["n"] == 1:
                    return httpx.Response(200, json={"tool": "walk_to", "arguments": {"target_name": "bookshelf"}})
                return httpx.Response(200, json={"reply": "Hermes HTTP walked to the bookshelf."})

            return httpx.Response(404, text="not found")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_store, _, _, _, agent = self._make_stack(tmp, httpx.MockTransport(gateway_handler))

            # Agent Zero mode
            cfg_store.update(
                {
                    "mode": "agent_zero",
                    "base_url": "http://127.0.0.1:50001/az/webhook",
                    "demo_mode": False,
                }
            )
            az_res = await agent.run_turn("az-1", "Inspect the couch")
            self.assertTrue(az_res["ok"])
            self.assertEqual(az_res["mode"], "agent_zero")
            self.assertEqual([t["tool"] for t in az_res["tool_calls"]], ["inspect_object"])
            self.assertIn("Agent Zero", az_res["reply"])

            # Hermes HTTP gateway mode
            cfg_store.update(
                {
                    "mode": "hermes",
                    "base_url": "http://127.0.0.1:50002/hermes/chat",
                    "demo_mode": False,
                }
            )
            h_http_res = await agent.run_turn("hermes-http-1", "Go to the bookshelf")
            self.assertTrue(h_http_res["ok"])
            self.assertEqual(h_http_res["mode"], "hermes")
            self.assertEqual([t["tool"] for t in h_http_res["tool_calls"]], ["walk_to"])
            self.assertIn("Hermes HTTP", h_http_res["reply"])

            # Hermes CLI safe subprocess mode (without shell=True)
            cli_script = Path(tmp) / "mock_hermes_cli.py"
            cli_script.write_text(
                "import json, sys\n"
                "payload = json.loads(sys.stdin.read())\n"
                "msg = payload.get('message', '')\n"
                "if msg.startswith('[TOOL RESULT:'):\n"
                "    print(json.dumps({'final_answer': 'Hermes CLI completed tool call.'}))\n"
                "else:\n"
                "    print(json.dumps({'tool': 'speak', 'arguments': {'text': 'Hello from Hermes CLI'}}))\n",
                encoding="utf-8",
            )
            cfg_store.update(
                {
                    "mode": "hermes",
                    "base_url": f"cli:{sys.executable} {cli_script}",
                    "demo_mode": False,
                }
            )
            h_conn = await agent.test_connection()
            self.assertTrue(h_conn["ok"])

            h_cli_res = await agent.run_turn("hermes-cli-1", "Say hello")
            self.assertTrue(h_cli_res["ok"])
            self.assertEqual(h_cli_res["mode"], "hermes")
            self.assertEqual(h_cli_res["transport"], "cli")
            self.assertEqual([t["tool"] for t in h_cli_res["tool_calls"]], ["speak"])
            self.assertIn("Hermes CLI completed", h_cli_res["reply"])


class TestFastAPIServerAndWebSocket(unittest.TestCase):
    """End-to-end tests for FastAPI REST endpoints and live /ws WebSocket streaming."""

    def test_rest_endpoints_config_masking_and_websocket_streaming(self) -> None:
        def mock_transport(request: httpx.Request) -> httpx.Response:
            if "duckduckgo.com" in str(request.url):
                return httpx.Response(
                    200,
                    text='<a class="result__a" href="https://example.org/ws">WS Search Result</a>',
                    headers={"content-type": "text/html"},
                )
            raise httpx.ConnectError("No local LLM running", request=request)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scanner = RoomScanner(root / "scans")
            app = create_app(
                base_dir=REPO_ROOT,
                config_store=cfg_store,
                memory=memory,
                scanner=scanner,
                transport=httpx.MockTransport(mock_transport),
            )

            with TestClient(app) as client:
                # GET / and /api/health
                r_index = client.get("/")
                self.assertEqual(r_index.status_code, 200)
                self.assertIn("RoomTwin Agent", r_index.text)

                r_health = client.get("/api/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertTrue(r_health.json()["ok"])

                # GET /api/scanner/status & fail-loud POST /api/scanner/scan when no D435i
                with mock.patch("backend.scanner.rs", None):
                    r_stat = client.get("/api/scanner/status")
                    self.assertEqual(r_stat.status_code, 200)
                    self.assertFalse(r_stat.json()["d435i_connected"])

                    r_scan = client.post("/api/scanner/scan", json={"scan_name": "hw_scan"})
                    self.assertEqual(r_scan.status_code, 503)
                    self.assertEqual(r_scan.json()["code"], "camera_not_detected")

                # POST /api/scanner/sample & GET /api/scene/current
                r_sample = client.post("/api/scanner/sample", json={"scan_name": "sample_studio"})
                self.assertEqual(r_sample.status_code, 200)
                self.assertTrue(r_sample.json()["ok"])

                r_scene = client.get("/api/scene/current")
                self.assertEqual(r_scene.status_code, 200)
                scene_body = r_scene.json()
                self.assertTrue(scene_body["ok"])
                self.assertGreater(scene_body["point_count"], 5000)

                # POST /api/scene/laptop persists manual placement
                r_lap = client.post(
                    "/api/scene/laptop",
                    json={"position": [1.1, 0.46, 0.05], "yaw": 0.75, "placed_on": "coffee_table"},
                )
                self.assertEqual(r_lap.status_code, 200)
                self.assertEqual(r_lap.json()["laptop_pose"]["position"], [1.1, 0.46, 0.05])
                r_scene_after = client.get("/api/scene/current").json()
                self.assertEqual(r_scene_after["laptop_pose"]["placed_on"], "coffee_table")

                # Strict /api/config API key masking
                secret_val = "rest-config-secret-5566"
                r_cfg_set = client.post(
                    "/api/config",
                    json={"api_key": secret_val, "model_name": "custom-model", "demo_mode": False},
                )
                self.assertEqual(r_cfg_set.status_code, 200)
                self.assertNotIn(secret_val, r_cfg_set.text)
                self.assertTrue(r_cfg_set.json()["api_key_set"])
                self.assertEqual(r_cfg_set.json()["api_key_masked"], "••••5566")

                r_cfg_get = client.get("/api/config")
                self.assertEqual(r_cfg_get.status_code, 200)
                self.assertNotIn("api_key", r_cfg_get.json())
                self.assertNotIn(secret_val, r_cfg_get.text)
                self.assertTrue(r_cfg_get.json()["api_key_set"])

                # POST /api/chat fails loudly when demo_mode=False and LLM unreachable
                r_chat_fail = client.post(
                    "/api/chat",
                    json={"session_id": "rest-fail", "message": "Walk to desk"},
                )
                self.assertEqual(r_chat_fail.status_code, 200)
                self.assertFalse(r_chat_fail.json()["ok"])
                self.assertEqual(r_chat_fail.json()["code"], "llm_unreachable")

                # Enable Demo Mode and verify POST /api/chat + sessions endpoints
                client.post("/api/config", json={"demo_mode": True})
                r_chat_demo = client.post(
                    "/api/chat",
                    json={"session_id": "rest-demo", "message": "Walk to couch and inspect it"},
                )
                self.assertEqual(r_chat_demo.status_code, 200)
                chat_demo_json = r_chat_demo.json()
                self.assertTrue(chat_demo_json["ok"])
                self.assertEqual([t["tool"] for t in chat_demo_json["tool_calls"]], ["walk_to", "inspect_object", "speak"])

                r_msgs = client.get("/api/sessions/rest-demo/messages")
                self.assertEqual(r_msgs.status_code, 200)
                self.assertGreaterEqual(len(r_msgs.json()["messages"]), 4)

                # Live WebSocket /ws ping, client_state, and chat streaming
                with client.websocket_connect("/ws?session_id=ws-demo") as ws:
                    ws.send_json({"type": "ping"})
                    self.assertEqual(ws.receive_json(), {"type": "pong"})

                    ws.send_json({"type": "client_state", "position": [0.0, 0.0, 1.4], "yaw": 0.0})
                    self.assertEqual(ws.receive_json()["type"], "client_state_ack")

                    ws.send_json(
                        {
                            "type": "chat",
                            "session_id": "ws-demo",
                            "message": "Walk to desk and inspect it",
                        }
                    )
                    received: list[dict[str, Any]] = []
                    for _ in range(30):
                        ev = ws.receive_json()
                        received.append(ev)
                        if ev.get("type") == "state" and ev.get("state") == "idle":
                            break

                    ev_types = {e["type"] for e in received}
                    self.assertTrue(
                        {"state", "tool_start", "path_planned", "avatar_move", "object_highlight", "tool_result", "speak", "assistant_reply"}.issubset(
                            ev_types
                        ),
                        f"Missing expected WS event types in {ev_types}",
                    )
                    self.assertEqual(received[-1], {"type": "state", "state": "idle"})

                # Clean up session via DELETE
                r_del = client.delete("/api/sessions/rest-demo")
                self.assertEqual(r_del.status_code, 200)
                self.assertTrue(r_del.json()["deleted"])

            gc.collect()


def _render_synthetic_rgbd_frame(
    *,
    width: int = 160,
    height: int = 120,
    fx: float = 150.0,
    fy: float = 150.0,
    cx: float = 80.0,
    cy: float = 60.0,
    depth_scale: float = 0.001,
    pose_yaw_deg: float = 0.0,
    pose_pitch_deg: float = -12.0,
    pose_roll_deg: float = 0.0,
    pose_xyz: list[float] | None = None,
    floor_y: float = -0.22,
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]] | None = None,
) -> dict[str, Any]:
    """Ray-cast a synthetic 3D room (floor + axis-aligned boxes) into aligned uint16 depth + RGB888 base64."""
    origin = np.array(pose_xyz if pose_xyz is not None else [0.0, 1.15, 0.0], dtype=np.float64)

    yaw = math.radians(pose_yaw_deg)
    pitch = math.radians(pose_pitch_deg)
    roll = math.radians(pose_roll_deg)
    cy_a, sy_a = math.cos(yaw), math.sin(yaw)
    cp_a, sp_a = math.cos(pitch), math.sin(pitch)
    cr_a, sr_a = math.cos(roll), math.sin(roll)
    ry = np.array([[cy_a, 0.0, sy_a], [0.0, 1.0, 0.0], [-sy_a, 0.0, cy_a]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp_a, -sp_a], [0.0, sp_a, cp_a]], dtype=np.float64)
    rz = np.array([[cr_a, -sr_a, 0.0], [sr_a, cr_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = ry @ rx @ rz

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dir_cam = np.stack([(uu - cx) / fx, -(vv - cy) / fy, -np.ones_like(uu)], axis=-1)
    # Parameter t equals exact camera-space forward depth z = -Z_cam
    dir_world = dir_cam @ rot.T  # (H, W, 3)

    best_t = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)

    # Intersect horizontal floor plane y = floor_y within room bounds [-2.6, 2.6] x [-2.6, 2.6]
    dy = dir_world[:, :, 1]
    hit_floor = dy < -1e-4
    t_floor_safe = np.where(hit_floor, (floor_y - origin[1]) / np.where(hit_floor, dy, -1.0), 0.0)
    fx_hit = origin[0] + t_floor_safe * dir_world[:, :, 0]
    fz_hit = origin[2] + t_floor_safe * dir_world[:, :, 2]
    floor_valid = (
        hit_floor
        & (t_floor_safe >= 0.3)
        & (t_floor_safe <= 4.3)
        & (np.abs(fx_hit) <= 2.6)
        & (np.abs(fz_hit) <= 2.6)
    )
    best_t = np.where(floor_valid, t_floor_safe, best_t)
    rgb[floor_valid] = np.array([72, 78, 92], dtype=np.uint8)

    # Intersect axis-aligned boxes (furniture, walls) via slab method
    for bmin, bmax, color in (boxes or []):
        bmin_arr = np.asarray(bmin, dtype=np.float64)
        bmax_arr = np.asarray(bmax, dtype=np.float64)
        parallel = np.abs(dir_world) <= 1e-8
        safe_d = np.where(parallel, 1.0, dir_world)
        t0 = (bmin_arr[None, None, :] - origin[None, None, :]) / safe_d
        t1 = (bmax_arr[None, None, :] - origin[None, None, :]) / safe_d
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)
        outside = parallel & ((origin[None, None, :] < bmin_arr[None, None, :]) | (origin[None, None, :] > bmax_arr[None, None, :]))
        t_enter = np.max(np.where(parallel, -np.inf, tmin), axis=-1)
        t_exit = np.min(np.where(parallel, np.inf, tmax), axis=-1)
        hit = (~np.any(outside, axis=-1)) & (t_exit >= np.maximum(t_enter, 0.3)) & (t_enter >= 0.3) & (t_enter <= 4.3)
        closer = hit & (t_enter < best_t)
        best_t = np.where(closer, t_enter, best_t)
        rgb[closer] = np.array(color, dtype=np.uint8)

    valid_depth = np.isfinite(best_t) & (best_t >= 0.25) & (best_t <= 4.5)
    depth_u16 = np.where(valid_depth, np.round(best_t / depth_scale), 0.0).clip(0, 65535).astype("<u2")

    return {
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "depth_scale": depth_scale,
        "pose_yaw_deg": pose_yaw_deg,
        "pose_pitch_deg": pose_pitch_deg,
        "pose_roll_deg": pose_roll_deg,
        "pose_xyz": origin.tolist(),
        "depth_u16_b64": base64.b64encode(depth_u16.tobytes()).decode("ascii"),
        "rgb_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
    }


class TestAndroidRGBDIngest(unittest.TestCase):
    """Unit and FastAPI integration tests for pure-NumPy Android D435i RGB-D keyframe ingest."""

    def _synthetic_room_boxes(self, floor_y: float = -0.22) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]]:
        return [
            # Desk / table in front (-Z): 1.2m x 0.76m x 0.70m resting on floor_y
            ((-0.60, floor_y, -1.85), (0.60, floor_y + 0.76, -1.15), (170, 120, 75)),
            # Tall shelf to the right (+X): 0.45m x 1.65m x 0.90m resting on floor_y
            ((1.45, floor_y, -0.45), (1.90, floor_y + 1.65, 0.45), (130, 95, 165)),
            # Back wall along z = -2.45: 4.8m wide x 2.10m tall
            ((-2.40, floor_y, -2.55), (2.40, floor_y + 2.10, -2.42), (90, 110, 130)),
        ]

    def test_ingest_pipeline_pure_numpy_ransac_objects_and_astar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scans_dir = Path(tmp) / "scans"
            scanner = RoomScanner(scans_dir)
            raw_floor_y = -0.22
            boxes = self._synthetic_room_boxes(floor_y=raw_floor_y)

            # Prove ZERO dependency on pyrealsense2 or open3d
            with mock.patch("backend.scanner.rs", None), mock.patch("backend.scanner.o3d", None):
                started = scanner.start_ingest_session("android_studio")
                self.assertTrue(started["ok"])
                ingest_id = started["ingest_id"]
                self.assertEqual(started["scan_name"], "android_studio")

                yaw_angles = [0.0, -35.0, -85.0, 45.0, 125.0, 180.0]
                prev_points = 0
                for idx, yaw_deg in enumerate(yaw_angles, start=1):
                    frame = _render_synthetic_rgbd_frame(
                        pose_yaw_deg=yaw_deg,
                        pose_pitch_deg=-15.0,
                        pose_roll_deg=0.0,
                        pose_xyz=[0.0, raw_floor_y + 1.15, 0.0],
                        floor_y=raw_floor_y,
                        boxes=boxes,
                    )
                    res = scanner.add_ingest_frame(ingest_id=ingest_id, **frame)
                    self.assertTrue(res["ok"], f"Frame {idx} failed: {res}")
                    self.assertEqual(res["ingest_id"], ingest_id)
                    self.assertEqual(res["frame_count"], idx)
                    self.assertGreater(res["points_accumulated"], prev_points)
                    self.assertLessEqual(res["points_accumulated"] - prev_points, 2500)
                    prev_points = res["points_accumulated"]

                finished = scanner.finish_ingest_session(ingest_id)
                self.assertTrue(finished["ok"], f"finish_ingest_session failed: {finished}")
                self.assertEqual(finished["source"], "android_d435i")
                self.assertEqual(finished["frame_count"], len(yaw_angles))
                self.assertGreater(finished["point_count"], 500)
                self.assertGreaterEqual(finished["object_count"], 2)

                scan_id = finished["scan_id"]
                self.assertEqual(scanner.get_active_scan_id(), scan_id)
                scan_dir = scans_dir / scan_id

                # 1. All 5 standard artifacts + scans/active.json must exist and be valid
                for fname in ("scene.ply", "scene.glb", "scene_objects.json", "occupancy_grid.json", "scene_points.json"):
                    fpath = scan_dir / fname
                    self.assertTrue(fpath.is_file(), f"Missing artifact: {fpath}")
                    self.assertGreater(fpath.stat().st_size, 0)
                self.assertTrue((scans_dir / "active.json").is_file())

                # Verify ASCII PLY header and exact vertex count
                ply_lines = (scan_dir / "scene.ply").read_text(encoding="ascii").splitlines()
                self.assertEqual(ply_lines[0], "ply")
                v_line = next(ln for ln in ply_lines[:15] if ln.startswith("element vertex "))
                v_count = int(v_line.split()[-1])
                end_hdr = ply_lines.index("end_header")
                self.assertEqual(len(ply_lines) - (end_hdr + 1), v_count)

                # Verify binary glTF 2.0 (.glb) header
                glb_bytes = (scan_dir / "scene.glb").read_bytes()
                magic, version, total_len = struct.unpack("<4sII", glb_bytes[:12])
                self.assertEqual(magic, b"glTF")
                self.assertEqual(version, 2)
                self.assertEqual(total_len, len(glb_bytes))

                # 2. Verify RANSAC floor leveling shifted floor from y=-0.22m to y=0.0m
                pts_json = json.loads((scan_dir / "scene_points.json").read_text(encoding="utf-8"))
                pts_arr = np.asarray(pts_json["positions"], dtype=np.float32).reshape(-1, 3)
                floor_band = pts_arr[pts_arr[:, 1] < 0.08]
                self.assertGreater(floor_band.shape[0], 100)
                self.assertAlmostEqual(float(np.median(floor_band[:, 1])), 0.0, delta=0.04)

                # 3. Verify perimeter walls extracted + semantic furniture detection + laptop placement on desk
                objs_meta = json.loads((scan_dir / "scene_objects.json").read_text(encoding="utf-8"))
                self.assertEqual(objs_meta["floor_y"], 0.0)
                walls = objs_meta.get("walls") or []
                self.assertTrue(
                    any(w["id"] == "wall_north" for w in walls),
                    f"Expected wall_north in {walls}",
                )
                objects = objs_meta["objects"]
                self.assertTrue(all("furniture_type" in o for o in objects))
                table_objs = [o for o in objects if o["furniture_type"] in ("desk", "table")]
                self.assertGreaterEqual(len(table_objs), 1, f"Expected desk/table in {[o['name'] for o in objects]}")
                table = table_objs[0]
                self.assertAlmostEqual(table["bbox_max"][1], 0.76, delta=0.12)
                self.assertAlmostEqual(table["position"][0], 0.0, delta=0.35)
                self.assertAlmostEqual(table["position"][2], -1.5, delta=0.35)

                # Verify yaw-spread RGB+Depth keyframes were saved on disk
                kf_dir = scan_dir / "keyframes"
                self.assertTrue(kf_dir.is_dir())
                self.assertGreaterEqual(len(list(kf_dir.glob("frame_*.png"))), 2)
                self.assertGreaterEqual(len(list(kf_dir.glob("frame_*.npz"))), 2)

                laptop_pose = objs_meta["laptop_pose"]
                self.assertEqual(laptop_pose["placed_on"], table["name"])
                self.assertAlmostEqual(laptop_pose["position"][1], table["bbox_max"][1], delta=0.05)

                # 4. Verify occupancy grid marks table obstacle and leaves walkable floor free
                occ = json.loads((scan_dir / "occupancy_grid.json").read_text(encoding="utf-8"))
                self.assertAlmostEqual(occ["resolution"], 0.1, places=3)
                tc, tr = world_to_grid(table["position"][0], table["position"][2], occ)
                self.assertEqual(occ["grid"][tr][tc], 1, "Table center must be marked occupied")

                # 5. Verify A* walking in the newly ingested Android scan
                avatar_start = objs_meta["default_avatar_pose"]["position"]
                walk_to_table = plan_path(avatar_start, table["position"], occ, standoff_m=0.55)
                self.assertTrue(walk_to_table["ok"], f"A* path to table failed: {walk_to_table}")
                _assert_path_obstacle_free(self, walk_to_table["waypoints"], occ)

                # 6. Verify in-memory ingest buffer was deleted after finish
                reuse_finish = scanner.finish_ingest_session(ingest_id)
                self.assertFalse(reuse_finish["ok"])
                self.assertEqual(reuse_finish["code"], "unknown_ingest_session")

                reuse_frame = scanner.add_ingest_frame(
                    ingest_id=ingest_id,
                    **_render_synthetic_rgbd_frame(width=16, height=12, fx=15.0, fy=15.0, cx=8.0, cy=6.0),
                )
                self.assertFalse(reuse_frame["ok"])
                self.assertEqual(reuse_frame["code"], "unknown_ingest_session")

    def test_ingest_validation_and_empty_session_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scanner = RoomScanner(Path(tmp) / "scans")

            # Unknown session
            r_unk = scanner.finish_ingest_session("ing_does_not_exist")
            self.assertFalse(r_unk["ok"])
            self.assertEqual(r_unk["code"], "unknown_ingest_session")

            # Empty session (0 frames) fails cleanly and cleans up buffer
            s_empty = scanner.start_ingest_session("empty_scan")
            r_empty = scanner.finish_ingest_session(s_empty["ingest_id"])
            self.assertFalse(r_empty["ok"])
            self.assertEqual(r_empty["code"], "empty_ingest_session")
            self.assertEqual(scanner.finish_ingest_session(s_empty["ingest_id"])["code"], "unknown_ingest_session")

            # Validation errors on frame payload
            s_val = scanner.start_ingest_session("val_scan")
            iid = s_val["ingest_id"]

            # Oversized dimensions (> 640x480)
            r_big = scanner.add_ingest_frame(
                ingest_id=iid,
                width=800,
                height=480,
                fx=500.0,
                fy=500.0,
                cx=400.0,
                cy=240.0,
                depth_scale=0.001,
                depth_u16_b64="",
                rgb_b64="",
            )
            self.assertFalse(r_big["ok"])
            self.assertEqual(r_big["code"], "invalid_dimensions")

            # Bad base64
            r_b64 = scanner.add_ingest_frame(
                ingest_id=iid,
                width=4,
                height=4,
                fx=10.0,
                fy=10.0,
                cx=2.0,
                cy=2.0,
                depth_scale=0.001,
                depth_u16_b64="!!!not-valid-base64!!!",
                rgb_b64="AAAA",
            )
            self.assertFalse(r_b64["ok"])
            self.assertEqual(r_b64["code"], "invalid_base64")

            # Wrong byte length for depth/rgb
            r_len = scanner.add_ingest_frame(
                ingest_id=iid,
                width=4,
                height=4,
                fx=10.0,
                fy=10.0,
                cx=2.0,
                cy=2.0,
                depth_scale=0.001,
                depth_u16_b64=base64.b64encode(b"\x00" * 10).decode("ascii"),
                rgb_b64=base64.b64encode(b"\x00" * (4 * 4 * 3)).decode("ascii"),
            )
            self.assertFalse(r_len["ok"])
            self.assertEqual(r_len["code"], "invalid_payload_size")

            # Valid frame with all-zero depth -> 0 valid points -> finish fails cleanly
            r_zero = scanner.add_ingest_frame(
                ingest_id=iid,
                width=8,
                height=8,
                fx=10.0,
                fy=10.0,
                cx=4.0,
                cy=4.0,
                depth_scale=0.001,
                depth_u16_b64=base64.b64encode(b"\x00" * (8 * 8 * 2)).decode("ascii"),
                rgb_b64=base64.b64encode(b"\x00" * (8 * 8 * 3)).decode("ascii"),
            )
            self.assertTrue(r_zero["ok"])
            self.assertEqual(r_zero["points_accumulated"], 0)

            r_fin_zero = scanner.finish_ingest_session(iid)
            self.assertFalse(r_fin_zero["ok"])
            self.assertEqual(r_fin_zero["code"], "empty_ingest_session")

    def test_fastapi_ingest_endpoints_ws_broadcast_and_walking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scanner = RoomScanner(root / "scans")
            app = create_app(
                base_dir=REPO_ROOT,
                config_store=cfg_store,
                memory=memory,
                scanner=scanner,
            )
            raw_floor_y = -0.18
            boxes = self._synthetic_room_boxes(floor_y=raw_floor_y)

            with mock.patch("backend.scanner.rs", None), mock.patch("backend.scanner.o3d", None):
                with TestClient(app) as client:
                    # Unknown ingest_id -> 404
                    r_bad_fin = client.post("/api/scanner/ingest/finish", json={"ingest_id": "ing_missing"})
                    self.assertEqual(r_bad_fin.status_code, 404)

                    # Start ingest session
                    r_start = client.post("/api/scanner/ingest/start", json={"scan_name": "android_d435i"})
                    self.assertEqual(r_start.status_code, 200)
                    start_body = r_start.json()
                    self.assertTrue(start_body["ok"])
                    ingest_id = start_body["ingest_id"]

                    # Invalid payload returns 400
                    r_bad_frame = client.post(
                        "/api/scanner/ingest/frame",
                        json={
                            "ingest_id": ingest_id,
                            "width": 700,
                            "height": 480,
                            "fx": 150.0,
                            "fy": 150.0,
                            "cx": 80.0,
                            "cy": 60.0,
                            "depth_scale": 0.001,
                            "depth_u16_b64": "",
                            "rgb_b64": "",
                        },
                    )
                    self.assertEqual(r_bad_frame.status_code, 400)

                    # Stream 4 synthetic multi-yaw RGB-D frames
                    for i, yaw_deg in enumerate([0.0, -45.0, -90.0, 50.0], start=1):
                        frame = _render_synthetic_rgbd_frame(
                            pose_yaw_deg=yaw_deg,
                            pose_pitch_deg=-15.0,
                            pose_roll_deg=0.0,
                            pose_xyz=[0.0, raw_floor_y + 1.15, 0.0],
                            floor_y=raw_floor_y,
                            boxes=boxes,
                        )
                        r_fr = client.post(
                            "/api/scanner/ingest/frame",
                            json={"ingest_id": ingest_id, **frame},
                        )
                        self.assertEqual(r_fr.status_code, 200, r_fr.text)
                        self.assertEqual(r_fr.json()["frame_count"], i)

                    # Connect a live WebSocket client before finish to verify scene_updated broadcast
                    with client.websocket_connect("/ws?session_id=ingest-ws") as ws:
                        r_fin = client.post("/api/scanner/ingest/finish", json={"ingest_id": ingest_id})
                        self.assertEqual(r_fin.status_code, 200, r_fin.text)
                        fin_body = r_fin.json()
                        self.assertTrue(fin_body["ok"])
                        self.assertEqual(fin_body["source"], "android_d435i")
                        self.assertEqual(fin_body["frame_count"], 4)
                        self.assertGreater(fin_body["point_count"], 400)
                        self.assertGreaterEqual(fin_body["object_count"], 2)

                        ws_event = ws.receive_json()
                        self.assertEqual(ws_event["type"], "scene_updated")
                        self.assertEqual(ws_event["scan_id"], fin_body["scan_id"])

                    # GET /api/scene/current serves the newly ingested Android scan
                    r_scene = client.get("/api/scene/current")
                    self.assertEqual(r_scene.status_code, 200)
                    scene_body = r_scene.json()
                    self.assertTrue(scene_body["ok"])
                    self.assertEqual(scene_body["source"], "android_d435i")
                    self.assertEqual(scene_body["scan_id"], fin_body["scan_id"])

                    # Enable demo mode and confirm avatar walks cleanly to the detected desk in the ingested room
                    client.post("/api/config", json={"demo_mode": True})
                    r_walk = client.post(
                        "/api/chat",
                        json={"session_id": "ingest-walk", "message": "Walk to the desk"},
                    )
                    self.assertEqual(r_walk.status_code, 200)
                    walk_json = r_walk.json()
                    self.assertTrue(walk_json["ok"], walk_json)
                    walk_calls = [tc for tc in walk_json["tool_calls"] if tc["tool"] == "walk_to"]
                    self.assertGreaterEqual(len(walk_calls), 1)
                    self.assertTrue(walk_calls[0]["result"]["ok"])
                    _assert_path_obstacle_free(
                        self,
                        walk_calls[0]["result"]["waypoints"],
                        scene_body["occupancy_grid"],
                    )

            gc.collect()


class TestRoomFileUpload(unittest.TestCase):
    """Tests for uploading downloaded .ply (ASCII & binary) and .glb room files via RoomScanner and FastAPI."""

    def _build_binary_le_ply(self, points: np.ndarray, colors_u8: np.ndarray) -> bytes:
        pts = np.asarray(points, dtype="<f4").reshape(-1, 3)
        cols = np.asarray(colors_u8, dtype=np.uint8).reshape(-1, 3)
        n = pts.shape[0]
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")
        rec_dtype = np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
        )
        arr = np.empty(n, dtype=rec_dtype)
        arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        arr["r"], arr["g"], arr["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
        return header + arr.tobytes()

    def _build_glb_custom(self, points: np.ndarray, colors_u8: np.ndarray | None = None) -> bytes:
        pts = np.ascontiguousarray(np.asarray(points, dtype="<f4").reshape(-1, 3))
        n = int(pts.shape[0])
        pos_bytes = pts.tobytes()
        buffer_views: list[dict[str, Any]] = [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962}
        ]
        accessors: list[dict[str, Any]] = [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": n,
                "type": "VEC3",
                "min": [float(v) for v in pts.min(axis=0)],
                "max": [float(v) for v in pts.max(axis=0)],
            }
        ]
        attrs: dict[str, int] = {"POSITION": 0}
        bin_data = pos_bytes

        if colors_u8 is not None:
            cols = np.ascontiguousarray(np.asarray(colors_u8, dtype=np.uint8).reshape(-1, 3))
            col_bytes = cols.tobytes()
            pad_mid = (-len(bin_data)) % 4
            if pad_mid:
                bin_data += b"\x00" * pad_mid
            col_offset = len(bin_data)
            bin_data += col_bytes
            buffer_views.append(
                {"buffer": 0, "byteOffset": col_offset, "byteLength": len(col_bytes), "target": 34962}
            )
            accessors.append(
                {
                    "bufferView": 1,
                    "componentType": 5121,  # UNSIGNED_BYTE
                    "normalized": True,
                    "count": n,
                    "type": "VEC3",
                }
            )
            attrs["COLOR_0"] = 1

        bin_pad = (-len(bin_data)) % 4
        if bin_pad:
            bin_data += b"\x00" * bin_pad

        doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": attrs, "mode": 0}]}],
            "buffers": [{"byteLength": len(bin_data)}],
            "bufferViews": buffer_views,
            "accessors": accessors,
        }
        json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        json_pad = (-len(json_bytes)) % 4
        if json_pad:
            json_bytes += b" " * json_pad

        total = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
        return (
            struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<II", len(json_bytes), 0x4E4F534A)
            + json_bytes
            + struct.pack("<II", len(bin_data), 0x004E4942)
            + bin_data
        )

    def test_upload_ply_and_glb_via_fastapi_and_ws_broadcast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Generate sample room artifacts in a separate source directory so we upload them into a clean server
            src_scanner = RoomScanner(root / "source_scans")
            sample = src_scanner.generate_sample_room("sample_studio")
            self.assertTrue(sample["ok"])
            ply_bytes = Path(sample["artifacts"]["ply"]).read_bytes()
            glb_bytes = Path(sample["artifacts"]["glb"]).read_bytes()

            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scans_dir = root / "scans"
            scanner = RoomScanner(scans_dir)
            app = create_app(
                base_dir=REPO_ROOT,
                config_store=cfg_store,
                memory=memory,
                scanner=scanner,
            )

            with mock.patch("backend.scanner.rs", None), mock.patch("backend.scanner.o3d", None):
                with TestClient(app) as client:
                    # 1. Reject unsupported extensions cleanly
                    r_bad_ext = client.post(
                        "/api/scanner/upload",
                        json={
                            "filename": "room.obj",
                            "content_b64": base64.b64encode(b"v 0 0 0\n").decode("ascii"),
                        },
                    )
                    self.assertEqual(r_bad_ext.status_code, 400)
                    self.assertFalse(r_bad_ext.json()["ok"])
                    self.assertEqual(r_bad_ext.json()["code"], "unsupported_file_type")

                    # Reject corrupt PLY & invalid base64
                    r_corrupt = client.post(
                        "/api/scanner/upload",
                        json={
                            "filename": "broken.ply",
                            "content_b64": base64.b64encode(b"not a ply file").decode("ascii"),
                        },
                    )
                    self.assertEqual(r_corrupt.status_code, 400)
                    self.assertFalse(r_corrupt.json()["ok"])
                    self.assertEqual(r_corrupt.json()["code"], "invalid_file")

                    r_bad_b64 = client.post(
                        "/api/scanner/upload",
                        json={"filename": "room.ply", "content_b64": "!!!not-base64!!!"},
                    )
                    self.assertEqual(r_bad_b64.status_code, 400)
                    self.assertEqual(r_bad_b64.json()["code"], "invalid_base64")

                    # Reject oversized (>30 MB) base64 payload cleanly with HTTP 413
                    oversized_b64 = "A" * (41 * 1024 * 1024)
                    r_big = client.post(
                        "/api/scanner/upload",
                        json={"filename": "huge.ply", "content_b64": oversized_b64},
                    )
                    self.assertEqual(r_big.status_code, 413)
                    self.assertFalse(r_big.json()["ok"])
                    self.assertEqual(r_big.json()["code"], "file_too_large")

                    # 2. Upload ASCII .ply AND binary .glb with live WebSocket listener verifying scene_updated
                    with client.websocket_connect("/ws?session_id=upload-ws") as ws:
                        # Upload scene.ply (also exercises data-URL prefix stripping)
                        ply_b64 = "data:application/octet-stream;base64," + base64.b64encode(ply_bytes).decode("ascii")
                        r_ply = client.post(
                            "/api/scanner/upload",
                            json={
                                "filename": "downloaded_room.ply",
                                "content_b64": ply_b64,
                                "scan_name": "my_uploaded_ply",
                            },
                        )
                        self.assertEqual(r_ply.status_code, 200, r_ply.text)
                        ply_res = r_ply.json()
                        self.assertTrue(ply_res["ok"])
                        self.assertEqual(ply_res["source"], "uploaded_file")
                        self.assertGreater(ply_res["point_count"], 1000)
                        self.assertGreaterEqual(ply_res["object_count"], 2)

                        ws_ev_ply = ws.receive_json()
                        self.assertEqual(ws_ev_ply, {"type": "scene_updated", "scan_id": ply_res["scan_id"]})

                        # Verify all 5 standard artifacts + active.json exist on disk
                        ply_scan_dir = scans_dir / ply_res["scan_id"]
                        for fname in ("scene.ply", "scene.glb", "scene_objects.json", "occupancy_grid.json", "scene_points.json"):
                            self.assertTrue((ply_scan_dir / fname).is_file(), f"Missing {fname} after PLY upload")
                            self.assertGreater((ply_scan_dir / fname).stat().st_size, 0)
                        self.assertTrue((scans_dir / "active.json").is_file())

                        # Upload scene.glb
                        glb_b64 = base64.b64encode(glb_bytes).decode("ascii")
                        r_glb = client.post(
                            "/api/scanner/upload",
                            json={
                                "filename": "downloaded_room.glb",
                                "content_b64": glb_b64,
                                "scan_name": "my_uploaded_glb",
                            },
                        )
                        self.assertEqual(r_glb.status_code, 200, r_glb.text)
                        glb_res = r_glb.json()
                        self.assertTrue(glb_res["ok"])
                        self.assertEqual(glb_res["source"], "uploaded_file")
                        self.assertGreater(glb_res["point_count"], 1000)
                        self.assertGreaterEqual(glb_res["object_count"], 2)

                        ws_ev_glb = ws.receive_json()
                        self.assertEqual(ws_ev_glb, {"type": "scene_updated", "scan_id": glb_res["scan_id"]})

                        glb_scan_dir = scans_dir / glb_res["scan_id"]
                        for fname in ("scene.ply", "scene.glb", "scene_objects.json", "occupancy_grid.json", "scene_points.json"):
                            self.assertTrue((glb_scan_dir / fname).is_file(), f"Missing {fname} after GLB upload")
                            self.assertGreater((glb_scan_dir / fname).stat().st_size, 0)

                    # Verify active scene reflects the latest uploaded GLB and has leveled floor_y = 0.0
                    cur = client.get("/api/scene/current").json()
                    self.assertTrue(cur["ok"])
                    self.assertEqual(cur["scan_id"], glb_res["scan_id"])
                    self.assertEqual(cur["source"], "uploaded_file")
                    self.assertEqual(cur["floor_y"], 0.0)

            gc.collect()

    def test_binary_ply_and_uint8_or_colorless_glb_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scanner = RoomScanner(Path(tmp) / "scans")
            rng = np.random.default_rng(7)

            # Synthetic floor at y = -0.35m + a table cluster above it so RANSAC leveling & clustering work
            fx = rng.uniform(-2.0, 2.0, 900)
            fz = rng.uniform(-2.0, 2.0, 900)
            fy = np.full(900, -0.35) + rng.normal(0.0, 0.004, 900)
            floor_pts = np.stack([fx, fy, fz], axis=1)

            tx = rng.uniform(-0.5, 0.5, 400)
            tz = rng.uniform(-1.5, -0.8, 400)
            ty = rng.uniform(-0.35 + 0.18, -0.35 + 0.76, 400)
            table_pts = np.stack([tx, ty, tz], axis=1)

            pts = np.vstack([floor_pts, table_pts]).astype(np.float32)
            cols_u8 = np.full((pts.shape[0], 3), [120, 180, 220], dtype=np.uint8)

            # 1. Binary little-endian PLY
            bin_ply = self._build_binary_le_ply(pts, cols_u8)
            r_bin = scanner.import_point_cloud_file("binary_scan.ply", bin_ply)
            self.assertTrue(r_bin["ok"], r_bin)
            self.assertEqual(r_bin["source"], "uploaded_file")
            self.assertGreater(r_bin["point_count"], 200)
            self.assertEqual(r_bin["scene"]["floor_y"], 0.0)

            # 2. GLB with UNSIGNED_BYTE COLOR_0
            glb_u8 = self._build_glb_custom(pts, cols_u8)
            r_u8 = scanner.import_point_cloud_file("u8_colors.glb", glb_u8)
            self.assertTrue(r_u8["ok"], r_u8)
            self.assertEqual(r_u8["source"], "uploaded_file")
            self.assertGreater(r_u8["point_count"], 200)

            # 3. GLB without COLOR_0 accessor (must fill default color cleanly)
            glb_nocol = self._build_glb_custom(pts, colors_u8=None)
            r_nocol = scanner.import_point_cloud_file("no_colors.glb", glb_nocol)
            self.assertTrue(r_nocol["ok"], r_nocol)
            self.assertEqual(r_nocol["source"], "uploaded_file")
            self.assertGreater(r_nocol["point_count"], 200)

            # 4. Empty bytes rejected cleanly
            r_empty = scanner.import_point_cloud_file("empty.ply", b"")
            self.assertFalse(r_empty["ok"])
            self.assertEqual(r_empty["code"], "empty_file")


class TestBYOKPresetsAndCyberdeckPersonas(unittest.IsolatedAsyncioTestCase):
    """Tests for BYOK provider presets, Cyberdeck personas, OpenRouter/Gemini headers, and /api/config/models."""

    def test_presets_endpoint_persona_and_provider_persistence_and_legacy_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.json"
            # Legacy config.json without provider_preset or persona must load cleanly with defaults
            cfg_path.write_text(
                json.dumps(
                    {
                        "mode": "openai_compatible",
                        "base_url": "http://127.0.0.1:11434/v1",
                        "model_name": "llama3.2",
                    }
                ),
                encoding="utf-8",
            )
            cfg_store = ConfigStore(cfg_path, env_path=root / ".env")
            loaded = cfg_store.load()
            self.assertEqual(loaded.provider_preset, "gemini")
            self.assertEqual(loaded.persona, "swarm")

            memory = SessionMemory(root / "data" / "sessions.db")
            scanner = RoomScanner(root / "scans")
            app = create_app(
                base_dir=REPO_ROOT,
                config_store=cfg_store,
                memory=memory,
                scanner=scanner,
            )

            with TestClient(app) as client:
                # 1. GET /api/presets exposes all 6 providers and all 4 Cyberdeck personas
                r_presets = client.get("/api/presets")
                self.assertEqual(r_presets.status_code, 200)
                body = r_presets.json()
                self.assertTrue(body["ok"])
                providers = body["providers"]
                personas = body["personas"]

                self.assertEqual(
                    set(providers.keys()),
                    {"gemini", "openrouter", "groq", "openai", "ollama", "custom"},
                )
                self.assertEqual(
                    providers["gemini"]["base_url"],
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                )
                self.assertEqual(providers["gemini"]["default_model"], "gemini-2.5-flash")
                self.assertTrue(providers["gemini"]["requires_key"])
                self.assertEqual(providers["openrouter"]["base_url"], "https://openrouter.ai/api/v1")
                self.assertEqual(providers["groq"]["base_url"], "https://api.groq.com/openai/v1")
                self.assertEqual(providers["openai"]["base_url"], "https://api.openai.com/v1")
                self.assertFalse(providers["ollama"]["requires_key"])

                self.assertEqual(set(personas.keys()), {"swarm", "ada", "turing", "knuth"})
                self.assertEqual(personas["swarm"]["color"], "#00f0ff")
                self.assertEqual(personas["ada"]["color"], "#c084fc")
                self.assertEqual(personas["turing"]["color"], "#10b981")
                self.assertEqual(personas["knuth"]["color"], "#ffb020")
                for pid in ("swarm", "ada", "turing", "knuth"):
                    self.assertTrue(personas[pid]["name"])
                    self.assertTrue(personas[pid]["short"])
                    self.assertTrue(personas[pid]["tagline"])
                    self.assertTrue(personas[pid]["prompt_addon"])

                # 2. Switch across all 4 personas and provider presets, verify /api/config + /api/health
                for persona_id, preset_id in (
                    ("ada", "gemini"),
                    ("turing", "openrouter"),
                    ("knuth", "groq"),
                    ("swarm", "ollama"),
                ):
                    r_upd = client.post(
                        "/api/config",
                        json={"persona": persona_id, "provider_preset": preset_id},
                    )
                    self.assertEqual(r_upd.status_code, 200)
                    upd_json = r_upd.json()
                    self.assertEqual(upd_json["persona"], persona_id)
                    self.assertEqual(upd_json["provider_preset"], preset_id)

                    r_cfg = client.get("/api/config").json()
                    self.assertEqual(r_cfg["persona"], persona_id)
                    self.assertEqual(r_cfg["provider_preset"], preset_id)

                    r_health = client.get("/api/health").json()
                    self.assertEqual(r_health["persona"], persona_id)
                    self.assertEqual(r_health["provider_preset"], preset_id)

            gc.collect()

    async def test_persona_prompt_injection_openrouter_headers_and_gemini_compat(self) -> None:
        captured: list[dict[str, Any]] = []

        def mock_llm(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(
                {
                    "url": str(request.url),
                    "headers": {k.lower(): v for k, v in request.headers.items()},
                    "body": body,
                }
            )
            # On Gemini first call, return a tool call without an explicit id to verify normalization
            if "generativelanguage.googleapis.com" in str(request.url) and len(captured) == 2:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "type": "function",
                                            "function": {
                                                "name": "list_room_objects",
                                                "arguments": "{}",
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "Acknowledged."}}]},
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scanner = RoomScanner(root / "scans")
            scanner.generate_sample_room("sample_studio")
            transport = httpx.MockTransport(mock_llm)
            tools = RoomToolRegistry(scanner, config_store=cfg_store, transport=transport)
            agent = AgentOrchestrator(cfg_store, memory, tools, transport=transport)

            # 1. OpenRouter + Ada Lovelace persona
            cfg_store.update(
                {
                    "mode": "openai_compatible",
                    "provider_preset": "openrouter",
                    "persona": "ada",
                    "base_url": "https://openrouter.ai/api/v1",
                    "model_name": "google/gemini-2.5-flash",
                    "api_key": "sk-or-test-12345",
                    "demo_mode": False,
                }
            )
            res_or = await agent.run_turn("or-ada", "Describe the layout")
            self.assertTrue(res_or["ok"])
            self.assertEqual(len(captured), 1)
            req1 = captured[0]
            self.assertEqual(req1["url"], "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(req1["headers"]["authorization"], "Bearer sk-or-test-12345")
            self.assertEqual(req1["headers"]["http-referer"], "http://127.0.0.1:8090")
            self.assertEqual(req1["headers"]["x-title"], "RoomTwin Agent")
            sys_msg_1 = req1["body"]["messages"][0]["content"]
            self.assertIn("Ada Lovelace", sys_msg_1)
            self.assertIn("Creative spatial architect", sys_msg_1)

            # 2. Google Gemini OpenAI-compat + Alan Turing persona (with tool call round-trip)
            cfg_store.update(
                {
                    "mode": "openai_compatible",
                    "provider_preset": "gemini",
                    "persona": "turing",
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                    "model_name": "gemini-2.5-flash",
                    "api_key": "AIza-test-gemini-9999",
                    "demo_mode": False,
                }
            )
            res_gem = await agent.run_turn("gem-turing", "Audit the room inventory")
            self.assertTrue(res_gem["ok"])
            self.assertEqual(len(captured), 3)
            req2 = captured[1]
            self.assertEqual(
                req2["url"],
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            )
            self.assertEqual(req2["headers"]["authorization"], "Bearer AIza-test-gemini-9999")
            self.assertNotIn("http-referer", req2["headers"])
            self.assertIn("tools", req2["body"])
            self.assertEqual(req2["body"]["tool_choice"], "auto")
            sys_msg_2 = req2["body"]["messages"][0]["content"]
            self.assertIn("Alan Turing", sys_msg_2)
            self.assertIn("Systems & security analyst", sys_msg_2)
            self.assertNotIn("Ada Lovelace", sys_msg_2)
            # Second Gemini request must pair assistant tool_call id with tool message tool_call_id
            req3_msgs = captured[2]["body"]["messages"]
            asst_tc = next(m for m in req3_msgs if m["role"] == "assistant" and m.get("tool_calls"))
            tool_msg = next(m for m in req3_msgs if m["role"] == "tool")
            self.assertEqual(asst_tc["tool_calls"][0]["id"], tool_msg["tool_call_id"])

    def test_post_config_models_stored_key_overrides_and_headers(self) -> None:
        seen_requests: list[dict[str, Any]] = []

        def models_transport(request: httpx.Request) -> httpx.Response:
            seen_requests.append(
                {
                    "url": str(request.url),
                    "headers": {k.lower(): v for k, v in request.headers.items()},
                }
            )
            if "generativelanguage.googleapis.com" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "object": "list",
                        "data": [
                            {"id": "models/gemini-2.5-flash"},
                            {"id": "models/gemini-2.5-pro"},
                        ],
                    },
                )
            if "openrouter.ai" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": "google/gemini-2.5-flash"},
                            {"id": "anthropic/claude-3.5-sonnet"},
                        ]
                    },
                )
            return httpx.Response(404, text="not found")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scanner = RoomScanner(root / "scans")
            app = create_app(
                base_dir=REPO_ROOT,
                config_store=cfg_store,
                memory=memory,
                scanner=scanner,
                transport=httpx.MockTransport(models_transport),
            )

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ROOMTWIN_API_KEY", None)
                os.environ.pop("OPENAI_API_KEY", None)

                with TestClient(app) as client:
                    # 1. Remote endpoint without any stored or override key fails cleanly
                    r_missing = client.post(
                        "/api/config/models",
                        json={
                            "mode": "openai_compatible",
                            "base_url": "https://openrouter.ai/api/v1",
                            "api_key": "",
                        },
                    )
                    self.assertEqual(r_missing.status_code, 200)
                    self.assertFalse(r_missing.json()["ok"])
                    self.assertEqual(r_missing.json()["code"], "missing_api_key")

                    # 2. Save a Gemini key on server, then call POST /api/config/models with blank api_key
                    stored_secret = "AIza-stored-secret-5544"
                    client.post(
                        "/api/config",
                        json={
                            "provider_preset": "gemini",
                            "mode": "openai_compatible",
                            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                            "api_key": stored_secret,
                        },
                    )
                    r_gem_models = client.post("/api/config/models", json={"api_key": ""})
                    self.assertEqual(r_gem_models.status_code, 200)
                    gem_body = r_gem_models.json()
                    self.assertTrue(gem_body["ok"])
                    self.assertEqual(gem_body["models"], ["gemini-2.5-flash", "gemini-2.5-pro"])
                    self.assertNotIn(stored_secret, r_gem_models.text)
                    self.assertEqual(
                        seen_requests[-1]["url"],
                        "https://generativelanguage.googleapis.com/v1beta/openai/models",
                    )
                    self.assertEqual(
                        seen_requests[-1]["headers"]["authorization"],
                        f"Bearer {stored_secret}",
                    )

                    # 3. Unsaved form override for OpenRouter sends OpenRouter headers and override key
                    override_secret = "sk-or-override-8877"
                    r_or_models = client.post(
                        "/api/config/models",
                        json={
                            "mode": "openai_compatible",
                            "base_url": "https://openrouter.ai/api/v1",
                            "api_key": override_secret,
                        },
                    )
                    self.assertEqual(r_or_models.status_code, 200)
                    or_body = r_or_models.json()
                    self.assertTrue(or_body["ok"])
                    self.assertEqual(
                        or_body["models"],
                        ["google/gemini-2.5-flash", "anthropic/claude-3.5-sonnet"],
                    )
                    self.assertNotIn(override_secret, r_or_models.text)
                    self.assertEqual(seen_requests[-1]["url"], "https://openrouter.ai/api/v1/models")
                    self.assertEqual(
                        seen_requests[-1]["headers"]["authorization"],
                        f"Bearer {override_secret}",
                    )
                    self.assertEqual(
                        seen_requests[-1]["headers"]["http-referer"],
                        "http://127.0.0.1:8090",
                    )
                    self.assertEqual(seen_requests[-1]["headers"]["x-title"], "RoomTwin Agent")

            gc.collect()


class TestLLMModelFilteringAndRoomVision(unittest.IsolatedAsyncioTestCase):
    """Tests for non-chat model filtering, 404 chat probe detection, wall/furniture separation, PNG keyframes, AI Vision 2D->3D back-projection, and /api/scanner/redetect."""

    async def test_non_chat_model_filtering_and_recommended_sorting(self) -> None:
        def gemini_models_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "models/gemini-2.5-flash-preview-tts"},
                        {"id": "models/text-embedding-004"},
                        {"id": "models/imagen-3.0-generate-002"},
                        {"id": "models/veo-2.0-generate-001"},
                        {"id": "models/whisper-large-v3"},
                        {"id": "models/gemini-audio-preview"},
                        {"id": "models/aqa"},
                        {"id": "models/lyria-base"},
                        {"id": "models/gpt-4o-realtime-preview"},
                        {"id": "models/omni-moderation-latest"},
                        {"id": "models/dall-e-3"},
                        {"id": "models/speech-01"},
                        {"id": "models/gpt-4o-mini-transcribe"},
                        {"id": "models/text-bison-001"},
                        {"id": "models/gemini-1.5-flash"},
                        {"id": "models/gemini-2.0-flash"},
                        {"id": "models/gemini-2.5-pro"},
                        {"id": "models/gemini-2.5-flash"},
                    ],
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scanner = RoomScanner(root / "scans")
            tools = RoomToolRegistry(scanner, config_store=cfg_store)
            agent = AgentOrchestrator(cfg_store, memory, tools, transport=httpx.MockTransport(gemini_models_handler))
            cfg_store.update(
                {
                    "mode": "openai_compatible",
                    "provider_preset": "gemini",
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                    "api_key": "AIza-filter-test-1234",
                }
            )
            res = await agent.list_remote_models()
            self.assertTrue(res["ok"])
            self.assertEqual(
                res["models"],
                [
                    "gemini-2.5-flash",
                    "gemini-2.5-pro",
                    "gemini-2.0-flash",
                    "gemini-1.5-flash",
                ],
            )
            self.assertEqual(res["filtered_out"], 14)

    async def test_connection_and_run_turn_catch_non_chat_404_model(self) -> None:
        probe_payloads: list[dict[str, Any]] = []

        def gemini_tts_404_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash-preview-tts"}]})
            body = json.loads(request.content.decode("utf-8"))
            probe_payloads.append(body)
            model = body.get("model", "")
            if model == "gemini-2.5-flash-preview-tts":
                return httpx.Response(
                    404,
                    json={"error": {"message": "models/gemini-2.5-flash-preview-tts is not found for chat completions"}},
                )
            if model == "bad-modality-model":
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unsupported modality: audio-only model cannot be used for chat completions"}},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scanner = RoomScanner(root / "scans")
            scanner.generate_sample_room("sample_studio")
            transport = httpx.MockTransport(gemini_tts_404_handler)
            tools = RoomToolRegistry(scanner, config_store=cfg_store, transport=transport)
            agent = AgentOrchestrator(cfg_store, memory, tools, transport=transport)

            cfg_store.update(
                {
                    "mode": "openai_compatible",
                    "provider_preset": "gemini",
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                    "api_key": "AIza-tts-test-9999",
                    "model_name": "gemini-2.5-flash-preview-tts",
                    "demo_mode": False,
                }
            )

            # 1. test_connection() must probe /chat/completions and catch 404 TTS model cleanly
            conn_tts = await agent.test_connection()
            self.assertFalse(conn_tts["ok"])
            self.assertEqual(conn_tts["code"], "llm_model_not_supported")
            self.assertIn("gemini-2.5-flash-preview-tts", conn_tts["message"])
            self.assertIn("gemini-2.5-flash", conn_tts["message"])
            self.assertEqual(probe_payloads[0]["max_tokens"], 1)
            self.assertEqual(probe_payloads[0]["temperature"], 0)

            # 2. HTTP 400 unsupported modality is also caught by test_connection()
            cfg_store.update({"model_name": "bad-modality-model"})
            conn_400 = await agent.test_connection()
            self.assertFalse(conn_400["ok"])
            self.assertEqual(conn_400["code"], "llm_model_not_supported")
            self.assertIn("bad-modality-model", conn_400["message"])
            self.assertIn("gemini-2.5-flash", conn_400["message"])

            # 3. run_turn() emits a crystal-clear actionable 404 error naming the model & suggesting gemini-2.5-flash
            cfg_store.update({"model_name": "gemini-2.5-flash-preview-tts"})
            events: list[dict[str, Any]] = []
            turn_res = await agent.run_turn("tts-fail-1", "Walk to the desk", emit=events.append)
            self.assertFalse(turn_res["ok"])
            self.assertEqual(turn_res["code"], "llm_unreachable")
            self.assertIn("gemini-2.5-flash-preview-tts", turn_res["error"])
            self.assertIn("gemini-2.5-flash", turn_res["error"])
            self.assertTrue(
                any(e["type"] == "error" and "gemini-2.5-flash-preview-tts" in e["message"] for e in events)
            )

            # 4. Switching to valid chat model passes test_connection()
            cfg_store.update({"model_name": "gemini-2.5-flash"})
            conn_ok = await agent.test_connection()
            self.assertTrue(conn_ok["ok"])
            self.assertIn("gemini-2.5-flash", conn_ok["message"])

    def test_wall_extraction_separates_walls_from_furniture_and_splits_oversized_blobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scanner = RoomScanner(Path(tmp) / "scans")

            # 1. Sample room includes architectural walls + furniture_type on every object
            sample = scanner.generate_sample_room("sample_walls_check")
            self.assertTrue(sample["ok"])
            self.assertGreaterEqual(sample["wall_count"], 4)
            sample_scene = sample["scene"]
            self.assertGreaterEqual(len(sample_scene["walls"]), 4)
            self.assertTrue(all("furniture_type" in o for o in sample_scene["objects"]))

            # 2. Synthetic 4-walled room where furniture sits close to perimeter walls:
            #    walls must be extracted into `walls` and stripped BEFORE clustering so no giant 3.3m blob forms.
            rng = np.random.default_rng(101)
            pts_list: list[np.ndarray] = []
            cols_list: list[np.ndarray] = []

            def add_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, n: int, rgb: tuple[float, float, float]) -> None:
                px = rng.uniform(x0, x1, n)
                py = rng.uniform(y0, y1, n)
                pz = rng.uniform(z0, z1, n)
                pts_list.append(np.stack([px, py, pz], axis=1).astype(np.float32))
                cols_list.append(np.tile(np.array(rgb, dtype=np.float32), (n, 1)))

            # Floor (4.0m x 4.0m at y=0)
            add_box(-2.0, 2.0, -0.005, 0.005, -2.0, 2.0, 2500, (0.2, 0.22, 0.25))
            # 4 perimeter walls (height 2.45m)
            add_box(-2.0, 2.0, 0.0, 2.45, -2.05, -1.96, 1200, (0.4, 0.42, 0.48))  # north
            add_box(-2.0, 2.0, 0.0, 2.45, 1.96, 2.05, 1200, (0.4, 0.42, 0.48))   # south
            add_box(-2.05, -1.96, 0.0, 2.45, -2.0, 2.0, 1200, (0.4, 0.42, 0.48)) # west
            add_box(1.96, 2.05, 0.0, 2.45, -2.0, 2.0, 1200, (0.4, 0.42, 0.48))   # east

            # Desk near north-west corner (1.3m x 0.76m x 0.7m, starting 0.28m from wall)
            add_box(-1.68, -0.38, 0.70, 0.76, -1.68, -0.98, 450, (0.25, 0.22, 0.20))
            add_box(-1.68, -0.38, 0.05, 0.72, -1.68, -0.98, 250, (0.20, 0.20, 0.24))
            # Bookshelf near east wall (0.45m x 1.75m x 1.0m)
            add_box(1.15, 1.60, 0.05, 1.75, -0.50, 0.50, 500, (0.38, 0.26, 0.18))
            # Coffee table in center-south (1.1m x 0.44m x 0.65m)
            add_box(-0.55, 0.55, 0.38, 0.44, 0.40, 1.05, 420, (0.45, 0.34, 0.24))

            all_pts = np.vstack(pts_list)
            all_cols = np.vstack(cols_list)
            res = scanner._process_and_save_point_cloud(all_pts, all_cols, "walled_room", "test")
            self.assertTrue(res["ok"], res)
            scene = res["scene"]
            wall_ids = {w["id"] for w in scene["walls"]}
            self.assertEqual(wall_ids, {"wall_north", "wall_south", "wall_west", "wall_east"})

            interior_objs = [o for o in scene["objects"] if o["name"] != "laptop"]
            self.assertGreaterEqual(len(interior_objs), 3, f"Expected 3 separated furniture objects, got {interior_objs}")
            for obj in interior_objs:
                self.assertIn("furniture_type", obj)
                # No object should have fused with walls into a giant >2.3m x >2.3m blob
                self.assertFalse(
                    obj["dimensions"][0] > 2.3 and obj["dimensions"][2] > 2.3,
                    f"Giant merged blob detected: {obj}",
                )
            ftypes = {o["furniture_type"] for o in interior_objs}
            self.assertIn("desk", ftypes)
            self.assertIn("bookshelf", ftypes)
            self.assertIn("coffee_table", ftypes)

            # 3. Direct oversized blob splitting (>2.2m in both X and Z)
            blob_pts = np.vstack(
                [
                    np.column_stack([rng.uniform(-1.5, -0.2, 400), rng.uniform(0.15, 0.78, 400), rng.uniform(-1.5, -0.3, 400)]),
                    np.column_stack([rng.uniform(0.2, 1.5, 400), rng.uniform(0.15, 1.65, 400), rng.uniform(0.2, 1.5, 400)]),
                    # Thin noisy bridge connecting the two furniture pieces
                    np.column_stack([rng.uniform(-0.3, 0.3, 120), rng.uniform(0.20, 0.50, 120), rng.uniform(-0.3, 0.3, 120)]),
                ]
            ).astype(np.float32)
            blob_cols = np.full_like(blob_pts, 0.5)
            from backend.scanner import _split_oversized_cluster

            parts = _split_oversized_cluster(blob_pts, blob_cols, floor_y=0.0, max_span=2.2)
            self.assertGreaterEqual(len(parts), 2, "Oversized >2.2m x 2.2m blob must be subdivided")

    def test_keyframe_png_saving_ai_vision_backprojection_and_redetect_endpoint(self) -> None:
        vision_requests: list[dict[str, Any]] = []

        def vision_llm_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            vision_requests.append(body)
            # Verify base64 PNG data URL block was sent
            user_content = body["messages"][0]["content"]
            img_blocks = [b for b in user_content if isinstance(b, dict) and b.get("type") == "image_url"]
            self.assertGreaterEqual(len(img_blocks), 1)
            img_url = img_blocks[0]["image_url"]["url"]
            self.assertTrue(img_url.startswith("data:image/png;base64,"))
            # Return bounding boxes covering the desk (view 1: yaw=0) and bookshelf (view 2: yaw=-85)
            idx = len(vision_requests)
            if idx == 1:
                dets = [{"label": "desk", "box_2d": [460, 260, 880, 740]}]
            else:
                dets = [{"label": "bookshelf", "box_2d": [180, 260, 880, 740]}]
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": json.dumps(dets)}}]},
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_store = ConfigStore(root / "config.json", env_path=root / ".env")
            memory = SessionMemory(root / "data" / "sessions.db")
            scans_dir = root / "scans"
            scanner = RoomScanner(scans_dir)
            app = create_app(
                base_dir=REPO_ROOT,
                config_store=cfg_store,
                memory=memory,
                scanner=scanner,
                transport=httpx.MockTransport(vision_llm_handler),
            )

            raw_floor_y = -0.20
            boxes = [
                # Desk in front (-Z)
                ((-0.60, raw_floor_y, -1.85), (0.60, raw_floor_y + 0.76, -1.15), (170, 120, 75)),
                # Bookshelf to the right (+X)
                ((1.45, raw_floor_y, -0.45), (1.90, raw_floor_y + 1.65, 0.45), (130, 95, 165)),
                # Back wall along z = -2.45
                ((-2.40, raw_floor_y, -2.55), (2.40, raw_floor_y + 2.10, -2.42), (90, 110, 130)),
            ]

            with TestClient(app) as client:
                # 1. Ingest 2 yaw-spread RGB-D frames (demo_mode=True initially so finish doesn't auto-fire vision yet)
                client.post("/api/config", json={"demo_mode": True})
                iid = client.post("/api/scanner/ingest/start", json={"scan_name": "vision_room"}).json()["ingest_id"]
                for yaw_deg in (0.0, -85.0):
                    frame = _render_synthetic_rgbd_frame(
                        pose_yaw_deg=yaw_deg,
                        pose_pitch_deg=-15.0,
                        pose_roll_deg=0.0,
                        pose_xyz=[0.0, raw_floor_y + 1.15, 0.0],
                        floor_y=raw_floor_y,
                        boxes=boxes,
                    )
                    r_f = client.post("/api/scanner/ingest/frame", json={"ingest_id": iid, **frame})
                    self.assertEqual(r_f.status_code, 200)

                r_fin = client.post("/api/scanner/ingest/finish", json={"ingest_id": iid})
                self.assertEqual(r_fin.status_code, 200)
                fin_body = r_fin.json()
                self.assertTrue(fin_body["ok"])
                scan_id = fin_body["scan_id"]
                self.assertEqual(fin_body["keyframe_count"], 2)

                # Verify pure-Python PNG signature + IHDR dimensions + NPZ arrays on disk
                kf_dir = scans_dir / scan_id / "keyframes"
                png0 = (kf_dir / "frame_00.png").read_bytes()
                self.assertEqual(png0[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(png0[12:16], b"IHDR")
                png_w, png_h = struct.unpack(">II", png0[16:24])
                self.assertEqual((png_w, png_h), (160, 120))
                self.assertIn(b"IDAT", png0)
                self.assertIn(b"IEND", png0)

                with np.load(kf_dir / "frame_00.npz") as npz0:
                    self.assertEqual(npz0["depth_u16"].shape, (120, 160))
                    self.assertEqual(npz0["intrinsics"].shape, (7,))
                    self.assertEqual(npz0["pose"].shape, (6,))

                # 2. Configure BYOK Gemini key and call POST /api/scanner/redetect with live WS listener
                client.post(
                    "/api/config",
                    json={
                        "mode": "openai_compatible",
                        "provider_preset": "gemini",
                        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                        "api_key": "AIza-vision-test-7777",
                        "model_name": "gemini-2.5-flash",
                        "demo_mode": False,
                    },
                )
                with client.websocket_connect("/ws?session_id=vision-ws") as ws:
                    r_redetect = client.post("/api/scanner/redetect", json={"scan_id": scan_id, "use_vision": True})
                    self.assertEqual(r_redetect.status_code, 200, r_redetect.text)
                    red_body = r_redetect.json()
                    self.assertTrue(red_body["ok"])
                    self.assertEqual(red_body["scan_id"], scan_id)
                    self.assertEqual(red_body["method"], "ai_vision")
                    self.assertGreaterEqual(red_body["object_count"], 3)
                    self.assertGreaterEqual(red_body["wall_count"], 1)

                    ws_ev = ws.receive_json()
                    self.assertEqual(ws_ev["type"], "scene_updated")
                    self.assertEqual(ws_ev["scan_id"], scan_id)

                # Verify back-projected 3D desk & bookshelf coordinates align with leveled world
                objs = red_body["objects"]
                desk = next((o for o in objs if o["furniture_type"] == "desk"), None)
                shelf = next((o for o in objs if o["furniture_type"] == "bookshelf"), None)
                self.assertIsNotNone(desk, f"Missing vision-detected desk in {objs}")
                self.assertIsNotNone(shelf, f"Missing vision-detected bookshelf in {objs}")
                self.assertAlmostEqual(desk["position"][0], 0.0, delta=0.45)
                self.assertAlmostEqual(desk["position"][2], -1.5, delta=0.55)
                self.assertAlmostEqual(shelf["position"][0], 1.65, delta=0.45)
                self.assertEqual(red_body["laptop_pose"]["placed_on"], desk["name"])

                # 3. POST /api/scanner/redetect with use_vision=False falls back cleanly to geometric_3d
                r_geo = client.post("/api/scanner/redetect", json={"scan_id": scan_id, "use_vision": False})
                self.assertEqual(r_geo.status_code, 200)
                geo_body = r_geo.json()
                self.assertTrue(geo_body["ok"])
                self.assertEqual(geo_body["method"], "geometric_3d")
                self.assertGreaterEqual(geo_body["wall_count"], 1)

            gc.collect()


if __name__ == "__main__":
    unittest.main()
