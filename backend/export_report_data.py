
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
OUTPUT = ROOT / "report_data.zip"

SAMPLE_COUNT = 25

if not EXPERIMENTS.exists():
    raise SystemExit("No folder experiments")

sessions = sorted(
    p for p in EXPERIMENTS.iterdir()
    if p.is_dir() and p.name.startswith("session_")
)

if not sessions:
    raise SystemExit("No session_* folders found in experiments")

with ZipFile(
    OUTPUT, "w",
    compression=ZIP_DEFLATED,
    compresslevel=6
) as z:

    def add_file(path):
        z.write(path, path.relative_to(ROOT))

    for session in sessions:
        frames_dir = session / "frames"

        for path in session.rglob("*"):
            if not path.is_file():
                continue

            if frames_dir not in path.parents:
                add_file(path)

        frames = sorted(
            p for p in frames_dir.iterdir()
            if p.is_dir()
        ) if frames_dir.exists() else []

        n = len(frames)

        if n <= SAMPLE_COUNT:
            selected = set(frames)
        else:
            selected = {
                frames[round(i * (n - 1) / (SAMPLE_COUNT - 1))]
                for i in range(SAMPLE_COUNT)
            }

        for frame in frames:
            for path in frame.rglob("*"):
                if not path.is_file():
                    continue

                if frame in selected:
                    add_file(path)
                elif path.suffix.lower() in {
                    ".json", ".csv", ".txt"
                }:
                    add_file(path)

        print(
            f"{session.name}: "
            f"{n} frames, "
            f"{len(selected)} full samples"
        )

size_mb = OUTPUT.stat().st_size / (1024 ** 2)

print("\nExport completed!")
print(f"File: {OUTPUT}")
print(f"Size: {size_mb:.2f} MB")
