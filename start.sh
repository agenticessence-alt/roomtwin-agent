#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${ROOMTWIN_HOST:-127.0.0.1}"
PORT="${ROOMTWIN_PORT:-${HOLODECK_PORT:-8090}}"
INSTALL_SCANNER=0

for arg in "$@"; do
  case "$arg" in
    --install-scanner)
      INSTALL_SCANNER=1
      ;;
  esac
done

VENV_DIR="$SCRIPT_DIR/.venv"
PYTHON_BIN="$VENV_DIR/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[RoomTwin] Creating Python virtual environment at $VENV_DIR..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    "$HOME/.local/bin/uv" venv "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi

install_reqs() {
  local req_file="$1"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYTHON_BIN" -r "$req_file"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    "$HOME/.local/bin/uv" pip install --python "$PYTHON_BIN" -r "$req_file"
  else
    "$PYTHON_BIN" -m pip install -r "$req_file"
  fi
}

if ! "$PYTHON_BIN" -c "import fastapi, uvicorn, httpx, pydantic, numpy" >/dev/null 2>&1; then
  echo "[RoomTwin] Installing core dependencies..."
  install_reqs "$SCRIPT_DIR/requirements.txt"
fi

if [[ "$INSTALL_SCANNER" -eq 1 ]]; then
  echo "[RoomTwin] Installing optional RealSense D435i / Open3D / YOLO scanner dependencies..."
  install_reqs "$SCRIPT_DIR/requirements-scanner.txt"
fi

if ! "$PYTHON_BIN" - "$HOST" "$PORT" <<'PY'
import socket
import sys

host = sys.argv[1]
try:
    port = int(sys.argv[2])
except ValueError:
    print(f"[RoomTwin] ERROR: Invalid port '{sys.argv[2]}'.", file=sys.stderr)
    sys.exit(2)

infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
family, socktype, proto, _, sockaddr = infos[0]
with socket.socket(family, socktype, proto) as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(sockaddr)
    except OSError:
        sys.exit(1)
PY
then
  if [[ "$PORT" =~ ^[0-9]+$ ]]; then
    NEXT_PORT=$((PORT + 1))
  else
    NEXT_PORT=8091
  fi
  echo "[RoomTwin] ERROR: Port ${PORT} on ${HOST} is already in use." >&2
  echo "[RoomTwin] Stop the existing process or run on another port:" >&2
  echo "  ROOMTWIN_PORT=${NEXT_PORT} ./start.sh" >&2
  exit 1
fi

echo "[RoomTwin] Starting RoomTwin Agent on http://${HOST}:${PORT}"
exec "$PYTHON_BIN" -m uvicorn backend.server:app --host "$HOST" --port "$PORT"
