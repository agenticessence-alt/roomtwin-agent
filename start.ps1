<#
.SYNOPSIS
  Launch RoomTwin Agent on Windows 11 (ASUS ROG Strix G16 + Intel RealSense D435i).
.PARAMETER HostAddress
  Bind host address (default: 127.0.0.1).
.PARAMETER Port
  HTTP/WebSocket server port (default: 8090).
.PARAMETER InstallScanner
  Install optional RealSense D435i, Open3D, Ultralytics YOLO, and OpenCV dependencies.
#>
[CmdletBinding()]
param(
    [string]$HostAddress = $(if ($env:ROOMTWIN_HOST) { $env:ROOMTWIN_HOST } else { "127.0.0.1" }),
    [int]$Port = $(if ($env:ROOMTWIN_PORT) { [int]$env:ROOMTWIN_PORT } else { 8090 }),
    [switch]$InstallScanner
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$VenvDir = Join-Path $ScriptDir ".venv"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"

function Resolve-BasePython {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        return @("py", "-3")
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        return @("python")
    }
    throw "Python 3.10+ not found on PATH. Install Python 3.11+ from python.org or winget install Python.Python.3.11"
}

if (-not (Test-Path $PythonExe)) {
    Write-Host "[RoomTwin] Creating virtual environment at $VenvDir..." -ForegroundColor Cyan
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv venv $VenvDir
    } else {
        $basePy = Resolve-BasePython
        if ($basePy.Length -eq 2) {
            & $basePy[0] $basePy[1] -m venv $VenvDir
        } else {
            & $basePy[0] -m venv $VenvDir
        }
    }
}

function Install-Requirements([string]$ReqFile) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv pip install --python $PythonExe -r $ReqFile
    } else {
        & $PythonExe -m pip install --upgrade pip
        & $PythonExe -m pip install -r $ReqFile
    }
}

& $PythonExe -c "import fastapi, uvicorn, httpx, pydantic, numpy" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[RoomTwin] Installing core backend dependencies..." -ForegroundColor Cyan
    Install-Requirements (Join-Path $ScriptDir "requirements.txt")
}

if ($InstallScanner) {
    Write-Host "[RoomTwin] Installing Intel RealSense D435i + Open3D + Ultralytics YOLO scanner stack..." -ForegroundColor Cyan
    Install-Requirements (Join-Path $ScriptDir "requirements-scanner.txt")
}

Write-Host "[RoomTwin] Launching RoomTwin Agent at http://${HostAddress}:${Port}" -ForegroundColor Green
Write-Host "[RoomTwin] Tip: Plug Intel RealSense D435i into a USB 3.0 port, or click 'Sample Room' in the HUD." -ForegroundColor DarkCyan
& $PythonExe -m uvicorn backend.server:app --host $HostAddress --port $Port
