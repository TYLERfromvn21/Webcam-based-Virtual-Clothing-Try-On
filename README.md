# Virtual Try-On

A Flutter desktop app for trying on 3D T-shirts and trousers in a webcam feed. The Python backend fits garment meshes to the wearer and uses uploaded or built-in photos as textures.

```text
Flutter desktop app <-- JPEG over WebSocket --> FastAPI
                                  MediaPipe pose → 3D fitting → projection → composite
Flutter desktop app <-- wardrobe and photo extraction over REST --> FastAPI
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
cd backend
..\.venv\Scripts\python.exe run.py
```

Wait for `Uvicorn running on http://127.0.0.1:8000`.

Start Flutter in **Terminal 2**, from the repository root:

```powershell
cd frontend
flutter run -d windows
```

Keep the backend terminal open while using the app. Allow webcam access if Windows asks. Check the API at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health).

## Test garment extraction from PowerShell

Run from the repository root after setup. Replace the example path with your own photo showing the front of a shirt on a person. This command runs the app's photo extraction pipeline directly and writes images to `outputs/extract_top/person/<photo-name>/`.

```powershell
.\.venv\Scripts\python.exe scripts\test_extract_top.py "D:\Photos\shirt-on-person.jpg"
```

For a shirt by itself, use `--source product` with a transparent PNG or a product photo on a plain background. Product mode exports the input, the garment mask, and the canonical texture.

```powershell
.\.venv\Scripts\python.exe scripts\test_extract_top.py "backend\assets\garments\top_tee_blue.png" --source product
```

To test trousers, pass `--category bottom`. Outputs go to `outputs/extract_bottom/`.

```powershell
.\.venv\Scripts\python.exe scripts\test_extract_top.py "backend\assets\garments\bottom_jeans.png" --source product --category bottom
```

Use `--out "outputs\extract_top\my-test"` to choose the output folder. The command prints timings and exports completed stages even when an extraction step fails. It writes the diagnostic images to the output folder, separately from the app wardrobe.

### Import a folder

Keep tops and trousers in separate folders. Group photos by source as well. Use `--source product` for garments photographed on their own and `--source person` for photos of someone wearing them.

```powershell
.\.venv\Scripts\python.exe scripts\test_extract_top.py "D:\Photos\tops" --source product
.\.venv\Scripts\python.exe scripts\test_extract_top.py "D:\Photos\trousers" --source product --category bottom
```

Each photo gets its own output folder. Add `--add-to-wardrobe` to create wardrobe entries for successful extractions. Stop the backend before saving entries this way, then restart it to load them. Each run with this flag creates new entries. Folder processing uses the existing extraction model and the live fit still follows the webcam pose.

| Output for a photo of a person | What to check |
|---|---|
| `01_input.png`, `02_pose_region.png` | Resized input, detected skeleton and proposed shirt region |
| `03_skin_mask.png`, `04_person_mask.png` | Skin candidates and foreground confidence |
| `05_grabcut_seeds.png` | Black and gray mark certain and probable background. Green and yellow mark certain and probable garment. |
| `06_grabcut_mask.png`, `07_clean_mask.png` | Raw mask and mask after morphology, connected components and hole filling |
| `08_occlusion_mask.png`, `09_inpainted.png` | Pixels selected for inpainting and the repaired image |
| `10_alpha.png`, `11_photo_cutout.png` | Soft alpha and transparent cutout at the original pose |
| `12_canonical.png` | Final transparent texture. Front-view tops use bounding-box normalization and worn trousers use TPS. |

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
..\.venv\Scripts\python.exe -m pytest tests -q
```

Do not commit local environments, downloaded models, Flutter build output, or user-uploaded garments. `.gitignore` excludes `.venv/`, model files, Flutter build output, and generated user garment images. Built-in garments and source code are shared through Git. Keep `frontend/pubspec.lock` committed so collaborators resolve the same Dart package versions. Garments uploaded through the app are local to each developer unless intentionally shared.

## Using 3D try-on

1. Open the camera and select a top, trousers, or both from the wardrobe.
2. Keep your shoulders and waist visible. Step back until your ankles are in view when trying on trousers.
3. Turn slowly or bend one knee to see the mesh follow the pose. Pass a forearm in front of your chest to check depth ordering.
4. Enable **Show 3D mesh** in the toolbar to see the visible triangles. Use **Mirror view** if you prefer a reflected preview.

In **Add clothes from a photo**, select **On a person** whenever someone is wearing the item, including product photos with a white background. For worn trousers, include the waist, knees, and both ankles. Select **Garment only** for a transparent PNG or a front-facing product photo on a plain background. GrabCut uses colors connected to the image border for white and other plain backgrounds. For a garment by itself against a busy backdrop, export a transparent PNG with a tool such as [rembg](https://github.com/danielgatis/rembg) before importing.

Re-import previously extracted garments to update their saved textures. Turn off **Mirror view** if you want clothing text to read normally in the preview.

## How the webcam renderer works

- MediaPipe estimates 2D and 3D joints plus a person mask in a single inference pass. Adaptive temporal smoothing reduces small changes between frames.
- A pinhole camera fit places the estimated skeleton in camera coordinates. Elliptical cross-sections around the torso, pelvis and limbs form the garment meshes. Sleeves and trouser legs follow the observed joint angles.
- The renderer projects the triangles, samples the texture with perspective-correct UV coordinates, and uses a shared depth buffer to resolve overlapping garments and limbs. The person mask constrains which original arm pixels can cover the garment.
- Each Flutter connection sends one frame at a time. The backend keeps pose tracking and wardrobe selection local to that connection.

See [the algorithm map](docs/ALGORITHM_MAP.md) for the formulas, the chapter references from Szeliski's second edition, and the files to show in a report.

Set `show_pose_landmarks` in `backend/app/config.py` to draw the confident pose connections. The backend logs rolling averages for pose inference and 3D rendering. The renderer estimates camera intrinsics from `camera_horizontal_fov` in the same file.

## Limitations

- The camera tracks a single wearer. Depth and body measurements are estimated from one camera, so fast motion and landmarks hidden for long periods can affect the fit.
- Geometry uses parametric meshes for short-sleeve tops and long trousers. Fit represents approximate visual proportions. Fabric drape and garment size require separate input and modeling.
- A single photo supplies the front texture. The app approximates the back using colors from the garment's side seams.
- Uploaded photos work best with a clear front view. Product photos should have space between the garment and the image border.

## Repository layout

```text
backend/
  run.py                         Start the API server
  app/main.py                    REST endpoints and WebSocket
  app/config.py                  Backend and debug settings
  app/algorithms/                Individual computer-vision algorithms
  app/garment/                   Catalog, camera-space body fit, meshes, UV textures, and compositing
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
