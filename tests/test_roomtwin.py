"""Comprehensive automated test suite for RoomTwin Agent."""

from __future__ import annotations

import asyncio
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


if __name__ == "__main__":
    unittest.main()
