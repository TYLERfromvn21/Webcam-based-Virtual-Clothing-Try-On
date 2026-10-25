# Virtual Try-On

A Flutter desktop app for webcam-based virtual try-on, backed by a Python computer-vision API. It also supports extracting a garment from an uploaded photo.

```text
Flutter desktop app -- JPEG frames over WebSocket / REST requests --> FastAPI backend
                                                                    OpenCV + MediaPipe
```

Algorithms are organized by course slide or book chapter. See [docs/ALGORITHM_MAP.md](docs/ALGORITHM_MAP.md) for the algorithm-to-source map. Code, comments, and log messages are in English.

## Requirements

- Git
- Python **3.12** recommended (64-bit). Python 3.10+ may work; Python 3.14 is not recommended because some computer-vision packages may not support it yet.
- Flutter 3.22 or newer, with desktop support
- A webcam
- Windows: Visual Studio 2022 with the **Desktop development with C++** workload
- macOS: Xcode and command line tools
- Linux: a C++ build toolchain; GStreamer may be required by `camera_desktop`

Check the installed tools:

```powershell
py -3.12 --version
flutter --version
flutter doctor -v
```

## First-time setup on Windows

Run these commands from the repository root (`virtual_tryon`). The virtual environment uses Python 3.12 even if another Python version is the system default.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python scripts\download_models.py
cd frontend
flutter pub get
cd ..
```

`python --version` should report Python 3.12.x. If PowerShell blocks environment activation, run commands through the virtual environment directly, for example `.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt`.

The download script saves MediaPipe models under `backend/models/`. The backend prefers `pose_landmarker_full.task` when available and falls back to Lite. Model files are not committed to Git, so each developer downloads them once. Built-in sample garments are already in `backend/assets/garments/`; if they are missing, regenerate them with:

```powershell
python scripts\generate_sample_garments.py
```

## Run on Windows

Start the backend in **Terminal 1**, from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
cd backend
python run.py
```

Wait for `Uvicorn running on http://127.0.0.1:8000`. The startup log prints the selected pose model.

Start Flutter in **Terminal 2**, from the repository root:

```powershell
cd frontend
flutter run -d windows
```

Keep the backend terminal open while using the app. Allow webcam access if Windows asks. Check the API at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health).

## macOS and Linux

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
python scripts/download_models.py
cd frontend && flutter pub get
```

Run the backend in one terminal (`source .venv/bin/activate`, then `cd backend && python run.py`) and Flutter in another:

```bash
cd frontend
flutter run -d macos   # or: -d linux
```

## Working with the repository

After pulling changes, refresh dependencies if their manifests changed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd frontend
flutter pub get
```

Run backend tests from the repository root with:

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -q
```

Do not commit local environments, downloaded models, Flutter build output, or user-uploaded garments. `.gitignore` excludes `.venv/`, model files, Flutter build output, and generated user garment images. Built-in garments and source code are shared through Git. Keep `frontend/pubspec.lock` committed so collaborators resolve the same Dart package versions. Garments uploaded through the app are local to each developer unless intentionally shared.

## Pose and garment debugging

In `backend/app/config.py`, set `show_pose_landmarks` to show or hide the pose skeleton and garment fitting anchors:

```python
show_pose_landmarks: bool = True
```

Green points have visibility of at least 0.5; red points have lower visibility. Yellow lines connect pose landmarks. Magenta points show the shirt fitting anchors. Restart the backend after changing the setting.

## Project status

| Phase | Scope | Status |
|---|---|---|
| 1 | Pose-driven tops, TPS warp, cylinder shading, alpha compositing | Implemented; needs visual tuning |
| 2 | Photo garment extraction with GrabCut and canonicalization | Implemented; needs evaluation on varied photos |
| 3 | Bottoms and full 3D garment/body projection | Bottom fitting implemented; full 3D projection remains |

Suggested next work:

- Tune top anchor geometry and compare front-facing versus turned poses.
- Measure extraction IoU on varied photos with `backend/app/evaluation/iou_metric.py`.
- Implement the remaining 3D garment projection using `pinhole_projection.py` and `rotation_y`.
- Record ablations and per-stage timings for the project report.

## Limitations

- The app processes one wearer at a time.
- Garments are flat templates fitted with 2D warping. Fast movement, crossed arms, and strong side turns can still look inaccurate; realistic wrapping requires a 3D garment/body representation.
- Photo extraction works best when one person and the garment area are clearly visible.
- If the person mask appears inverted, check the selected mask index in `backend/app/algorithms/book_ch06_recognition/person_segmentation.py`.

## Repository layout

```text
backend/
  run.py                         Start the API server
  app/main.py                    REST endpoints and WebSocket
  app/config.py                  Backend and debug settings
  app/algorithms/                Individual computer-vision algorithms
  app/garment/                   Catalog, anchors, fitting, and occlusion
  app/pipeline/                  Realtime and photo-extraction pipelines
  app/evaluation/                IoU, SSIM, and timing utilities
  assets/garments/               Shared built-in garments
  assets/user_garments/          Local extracted garments
  models/                        Downloaded MediaPipe model files
  tests/                         Backend tests
frontend/                        Flutter desktop application
scripts/                          Setup, model download, and asset utilities
docs/ALGORITHM_MAP.md             Algorithm-to-course reference map
```
