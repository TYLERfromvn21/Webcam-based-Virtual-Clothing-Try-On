"""Garment catalog: built-in wardrobe + user-extracted garments."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..config import ASSETS_DIR, BUILTIN_GARMENT_DIR, USER_GARMENT_DIR


@dataclass
class Garment:
    id: str
    name: str
    category: str                      # "top" or "bottom"
    image_path: Path
    anchors: dict[str, tuple[float, float]]
    is_user: bool = False
    _rgba: np.ndarray | None = field(default=None, repr=False)

    @property
    def rgba(self) -> np.ndarray:
        """BGRA uint8 image (OpenCV channel order), loaded lazily and cached."""
        if self._rgba is None:
            img = cv2.imread(str(self.image_path), cv2.IMREAD_UNCHANGED)
            if img is None or img.ndim != 3 or img.shape[2] != 4:
                raise ValueError(f"Garment image must be a 4-channel PNG: {self.image_path}")
            self._rgba = img
        return self._rgba

    def public_dict(self) -> dict:
        rel = self.image_path.relative_to(ASSETS_DIR).as_posix()
        return {"id": self.id, "name": self.name, "category": self.category,
                "image_url": f"/assets/{rel}", "is_user": self.is_user}


class GarmentCatalog:
    def __init__(self) -> None:
        self._items: dict[str, Garment] = {}
        self.reload()

    def reload(self) -> None:
        self._items.clear()
        self._load(BUILTIN_GARMENT_DIR, is_user=False)
        self._load(ASSETS_DIR / "tryon_sample", is_user=False)  # optional extracted demo, separate index
        self._load(USER_GARMENT_DIR, is_user=True)

    def _load(self, directory: Path, is_user: bool) -> None:
        index = directory / "catalog.json"
        if not index.exists():
            return
        for entry in json.loads(index.read_text(encoding="utf-8")).get("garments", []):
            path = directory / entry["image"]
            if path.exists():
                anchors = {k: tuple(v) for k, v in entry["anchors"].items()}
                self._items[entry["id"]] = Garment(
                    entry["id"], entry["name"], entry["category"], path, anchors, is_user)

    def all(self) -> list[Garment]:
        return list(self._items.values())

    def get(self, garment_id: str | None) -> Garment | None:
        return self._items.get(garment_id) if garment_id else None

    def add_user_garment(
        self, name: str, category: str, rgba_bgra: np.ndarray, anchors: dict[str, tuple[float, float]]
    ) -> Garment:
        """Persist an extracted garment to assets/user_garments and register it."""
        USER_GARMENT_DIR.mkdir(parents=True, exist_ok=True)
        gid = f"user_{uuid.uuid4().hex[:8]}"
        filename = f"{gid}.png"
        cv2.imwrite(str(USER_GARMENT_DIR / filename), rgba_bgra)
        index = USER_GARMENT_DIR / "catalog.json"
        data = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {"garments": []}
        data["garments"].append({"id": gid, "name": name, "category": category, "image": filename,
                                 "anchors": {k: list(v) for k, v in anchors.items()}})
        index.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.reload()
        return self._items[gid]

    def delete_user_garment(self, garment_id: str) -> bool:
        g = self._items.get(garment_id)
        if g is None or not g.is_user:
            return False
        index = USER_GARMENT_DIR / "catalog.json"
        data = json.loads(index.read_text(encoding="utf-8"))
        data["garments"] = [e for e in data["garments"] if e["id"] != garment_id]
        index.write_text(json.dumps(data, indent=2), encoding="utf-8")
        g.image_path.unlink(missing_ok=True)
        self.reload()
        return True
