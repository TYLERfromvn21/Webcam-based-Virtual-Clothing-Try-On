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
        self._items = {
            **self._load(BUILTIN_GARMENT_DIR, is_user=False),
            **self._load(USER_GARMENT_DIR, is_user=True),
        }

    def _load(self, directory: Path, is_user: bool) -> dict[str, Garment]:
        items = {}
        index = directory / "catalog.json"
        if not index.exists():
            return items
        for entry in json.loads(index.read_text(encoding="utf-8")).get("garments", []):
            path = directory / entry["image"]
            if path.exists():
                anchors = {k: tuple(v) for k, v in entry["anchors"].items()}
                items[entry["id"]] = Garment(
                    entry["id"], entry["name"], entry["category"], path, anchors, is_user)
        return items

    @staticmethod
    def _save_index(index: Path, data: dict) -> None:
        temporary = index.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(index)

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
        path = USER_GARMENT_DIR / filename
        index = USER_GARMENT_DIR / "catalog.json"
        data = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {"garments": []}
        data["garments"].append({"id": gid, "name": name, "category": category, "image": filename,
                                 "anchors": {k: list(v) for k, v in anchors.items()}})
        if not cv2.imwrite(str(path), rgba_bgra):
            raise OSError(f"Could not write garment image: {path}")
        try:
            self._save_index(index, data)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        garment = Garment(gid, name, category, path, anchors, is_user=True, _rgba=rgba_bgra)
        self._items = {**self._items, gid: garment}
        return garment

    def delete_user_garment(self, garment_id: str) -> bool:
        g = self._items.get(garment_id)
        if g is None or not g.is_user:
            return False
        index = USER_GARMENT_DIR / "catalog.json"
        data = json.loads(index.read_text(encoding="utf-8"))
        data["garments"] = [e for e in data["garments"] if e["id"] != garment_id]
        self._save_index(index, data)
        items = self._items.copy()
        del items[garment_id]
        self._items = items
        g.image_path.unlink(missing_ok=True)
        return True
