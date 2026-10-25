"""Patch the generated Flutter platform folders so the OS can ask for webcam access.

Run AFTER `flutter create` (setup.sh / setup.ps1 do this for you). Safe to run repeatedly.

macOS : adds NSCameraUsageDescription to Info.plist, and the camera + network-client
        entitlements (the app is sandboxed; it must be allowed to use the camera and to
        connect to the local Python backend).
Windows / Linux: no manifest change is needed; Windows shows its own consent prompt and the
        setting lives in Settings > Privacy & security > Camera.
"""
from __future__ import annotations

import plistlib
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
MAC_RUNNER = FRONTEND / "macos" / "Runner"


def patch_plist(path: Path, updates: dict) -> None:
    if not path.exists():
        print(f"[skip] {path} not found")
        return
    with path.open("rb") as f:
        data = plistlib.load(f)
    data.update(updates)
    with path.open("wb") as f:
        plistlib.dump(data, f)
    print(f"[ok]   patched {path.relative_to(FRONTEND.parent)}")


def main() -> None:
    if not MAC_RUNNER.exists():
        print("No macos/ folder found; nothing to patch (run `flutter create` first).")
        return
    patch_plist(MAC_RUNNER / "Info.plist", {
        "NSCameraUsageDescription":
            "Virtual Try-On needs your camera to show clothes on you in real time.",
    })
    entitlements = {
        "com.apple.security.device.camera": True,
        "com.apple.security.network.client": True,
    }
    for name in ("DebugProfile.entitlements", "Release.entitlements"):
        patch_plist(MAC_RUNNER / name, entitlements)


if __name__ == "__main__":
    main()
