# TrackSight

Real-time multi-object tracking and scene analytics for computer vision, built by André Paulo Dantas de Araújo.

![TrackSight studio showing annotated tracks, motion trails, and live telemetry](docs/screenshot.png)

## Overview

TrackSight is a full-stack tracking studio. A FastAPI backend runs a CPU-only detection and tracking pipeline, while a Next.js interface lets you play sequences, tune association thresholds, and inspect per-track analytics.

Built-in urban, corridor, and highway sequences are generated procedurally, so the project runs without external model downloads. Custom image frames can also be uploaded and tracked.

## Architecture

```mermaid
flowchart LR
    UI[Next.js Studio] -->|REST| API[FastAPI]
    API --> SEQ[Procedural Sequences]
    API --> DET[OpenCV Detector]
    DET --> TRK[Kalman + Hungarian Tracker]
    TRK --> ZON[Zone and Line Analytics]
    TRK --> REN[Annotated Frame Renderer]
    ZON --> API
    REN --> API
    API --> UI
```

## Key Features

- Multi-object tracking with Kalman prediction, IoU matching, and Hungarian assignment
- Persistent track IDs, motion trails, and velocity vectors
- Zone intrusion alerts and counting-line crossings
- Live confidence and IoU threshold controls
- Per-frame FPS, latency, and confidence telemetry
- Per-track dwell time, speed, path length, and class distribution
- Deterministic synthetic sequences plus custom frame upload
- CPU-only execution with no external dataset or weight downloads

## Tech Stack

| Layer | Tools |
| --- | --- |
| Backend | Python 3.11+, FastAPI, OpenCV, NumPy, SciPy |
| Frontend | Next.js App Router, TypeScript, Tailwind CSS |
| Tracking | Kalman filter, IoU association, Hungarian algorithm |
| DevOps | Docker Compose, GitHub Actions, isolated Python virtualenv |

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/health` | Service liveness |
| GET | `/api/sequences` | List built-in and uploaded sequences |
| GET | `/api/sequences/{sequence_id}` | Sequence metadata |
| POST | `/api/sessions` | Open a tracking session |
| GET | `/api/sessions/{session_id}` | Current session state |
| POST | `/api/sessions/{session_id}/step` | Advance or rewind one frame |
| POST | `/api/sessions/{session_id}/seek` | Jump to a frame index |
| POST | `/api/sessions/{session_id}/reset` | Reset the tracker |
| PATCH | `/api/sessions/{session_id}/config` | Update confidence, IoU, and overlays |
| GET | `/api/sessions/{session_id}/frame/{frame_index}` | Annotated JPEG frame |
| GET | `/api/sessions/{session_id}/telemetry` | Current-frame telemetry |
| GET | `/api/sessions/{session_id}/analytics` | Track and scene analytics |
| POST | `/api/uploads` | Upload custom image frames |

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

## Local Setup

### Prerequisites

- Python 3.11 or newer
- Node.js 22 or newer
- npm

### One-command startup

```bash
chmod +x scripts/start.sh
./scripts/start.sh
```

The script creates an isolated `.venv`, installs backend dependencies, starts FastAPI on port 8000, and launches the Next.js studio on port 3000.

### Manual startup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000).

### Tests and production build

```bash
source .venv/bin/activate
cd backend
pytest -q

cd ../frontend
npm run lint
npm run build
```

### Docker

```bash
docker compose up --build
```

## Project Layout

```text
backend/app/api        HTTP routes
backend/app/vision     Detection, tracking, zones, rendering
backend/app/models     Request and response schemas
backend/tests          Pytest coverage for the pipeline and API
frontend/              Next.js tracking studio
scripts/start.sh       Multi-service local startup
docs/screenshot.png    Studio screenshot
```
