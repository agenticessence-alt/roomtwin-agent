# RoomTwin Agent

**RoomTwin Agent** is a local-first, embodied 3D AI room digital twin that scans your real room with an **Intel RealSense D435i** (RGB-D + IMU + Open3D + Ultralytics YOLO), builds a navigable 2D occupancy grid with real 8-connected A* obstacle avoidance, and drops a live holographic AI avatar into your scanned 3D room—complete with a 3D virtual laptop for live web search and browsing.

## Key Capabilities
- **RealSense D435i 3D Room Scanning (`backend/scanner.py`)**:
  - Captures aligned 640×480 RGB-D + optional IMU accel/gyro keyframes, fuses frames with Open3D ICP, levels the floor via RANSAC plane segmentation (`floor_y = 0.0`), projects non-floor obstacles into an inflated 2D `occupancy_grid.json`, and runs Ultralytics YOLO (`yolov8n.pt`) + depth deprojection (`rs2_deproject_pixel_to_point`) for 3D semantic object bounding boxes.
  - Saves 5 artifacts per scan under `scans/<scan_id>/`: `scene.ply`, `scene.glb` (glTF 2.0 binary), `scene_objects.json`, `occupancy_grid.json`, and `scene_points.json`.
  - Fails loudly (`camera_not_detected`) when a D435i is not attached—never fakes a hardware scan.
- **Instant Sample Studio Room**:
  - One click on **Sample Room** generates a deterministic 6m × 5m ROG developer studio (~14,000 colored 3D points, desk, laptop spot, gaming chair, couch, coffee table, TV console, bookshelf, potted plant, floor lamp) so you can test A* navigation, object inspection, and the 3D virtual laptop immediately before plugging in the D435i.
- **Real 2D A* Pathfinding (`backend/pathfinding.py`)**:
  - 8-connected A* with strict diagonal corner-cutting prevention, obstacle standoff snapping facing the avatar, and collinear waypoint simplification.
- **Embodied AI Agent & BYOK LLM Support (`backend/agent.py`, `backend/tools.py`)**:
  - Supports **OpenAI-compatible** endpoints (Ollama `/v1`, OpenAI, OpenRouter, Groq, Gemini OpenAI endpoint, vLLM, LM Studio), **Agent Zero**, and **Hermes**.
  - Strictly BYOK (Bring Your Own Key): keys are never hardcoded, stored with `0600` file permissions in `config.json` (or read from `ROOMTWIN_API_KEY` / `OPENAI_API_KEY`), and always masked (`••••xxxx`) in API responses.
  - Optional explicit **Demo Mode** (off by default) executes real local spatial tools without an LLM.

---

## Quick Start — Windows 11 (ASUS ROG Strix G16 + Intel RealSense D435i)

1. **Prerequisites**:
   - Python 3.11+ (`winget install Python.Python.3.11`)
   - Intel RealSense SDK 2.0 / USB 3.0 driver (plug your D435i into a blue/SS USB 3.0 port on the ROG Strix G16)
2. **Launch with core dependencies**:
   ```powershell
   cd C:\path\to\roomtwin-agent
   powershell -ExecutionPolicy Bypass -File .\start.ps1
   ```
3. **Install RealSense D435i + Open3D + YOLO scanner stack and launch**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\start.ps1 -InstallScanner
   ```
4. Open **`http://127.0.0.1:8090`** in Edge or Chrome.

---

## Quick Start — Linux

```bash
cd /root/projects/roomtwin-agent
chmod +x start.sh
./start.sh
```

To also install the RealSense D435i + Open3D + YOLO scanner dependencies:
```bash
./start.sh --install-scanner
```

Custom port:
```bash
ROOMTWIN_PORT=8090 ./start.sh
```

---

## Configuring Your LLM (BYOK)

1. Click the **Settings** (gear icon) in the top-right HUD, or copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Choose your provider mode:
   - **OpenAI-Compatible**:
     - Ollama local: `base_url = http://127.0.0.1:11434/v1`, `model_name = llama3.2` (no API key required)
     - OpenAI / OpenRouter / Groq / Gemini: set `base_url`, `model_name`, and paste your API key (saved with `0600` permissions; never echoed back in plaintext)
   - **Agent Zero**: point `base_url` at your Agent Zero REST/webhook endpoint.
   - **Hermes**: point `base_url` at your local Hermes HTTP gateway or `cli:<command>`.
3. Click **Test Connection**, then **Save Settings**.
4. To explore the 3D avatar, A* obstacle avoidance, and virtual laptop offline without an LLM, toggle **Demo Mode** on in Settings.

---

## Scanning a Room

- **With Intel RealSense D435i**: Connect over USB 3.0, verify the top HUD `D435i` badge turns green, and click **Scan Room (D435i)** while slowly panning across the room.
- **Without a camera**: Click **Sample Room** to generate and activate the studio digital twin immediately.
- **Move Virtual Laptop**: Click **Place Laptop** in the top HUD and click any surface in the 3D scene to reposition and persist the laptop pose.

---

## Android D435i Companion APK

Scan a room straight from your Android phone (arm64-v8a) with an **Intel RealSense D435i**—streaming aligned 160×120 RGB-D + live phone IMU orientation directly into RoomTwin Agent running locally in **NetHunter / Termux** (`http://127.0.0.1:8090`, no `pyrealsense2` or `open3d` required) or over Wi-Fi to your **ROG Strix G16**:

1. **Download `RoomTwin-Scanner-arm64.apk`**:
   - Grab the latest APK from **GitHub Releases** (`android-scanner-latest`) or from the **Build RoomTwin Android D435i Scanner APK** GitHub Actions workflow artifact, then sideload it onto your Android phone.
2. **Start RoomTwin Agent**:
   - On the same phone (NetHunter / Termux):
     ```bash
     cd /path/to/roomtwin-agent
     ./start.sh
     ```
   - Or on a PC/laptop on the same Wi-Fi LAN (`ROOMTWIN_HOST=0.0.0.0 ./start.sh` or `start.ps1`) and enter `http://<LAN-IP>:8090` in the app's top URL bar.
3. **Connect & Map**:
   - Plug your **Intel RealSense D435i** into the phone via USB-C (**powered USB-C hub recommended** for stable USB power) and grant USB/Camera permission when prompted.
   - Verify the top badge turns green (`D435i LIVE · 15 FPS`), tap **Start Mapping**, and slowly pan around the room (keyframes stream every ~800 ms, or tap **Snap Frame** manually).
   - Tap **Finish & Build 3D Map** to run pure-NumPy RANSAC floor leveling, obstacle clustering, and 2D occupancy grid generation—then tap **Open RoomTwin 3D** to explore the newly scanned room immediately.

---

## Running Automated Tests

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -v
```
