"""FastAPI server: REST for the wardrobe + WebSocket for the realtime try-on stream.

Run:  cd backend && python run.py
Endpoints:
  GET    /health
  GET    /garments
  POST   /session/select       {"top_id": "...", "bottom_id": "..."}
  POST   /garments/extract     multipart: file, category, name, source
  DELETE /garments/{id}
  WS     /ws/tryon             JSON options and JPEG input, JPEG output
"""
from __future__ import annotations

import asyncio
import json
import logging

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import ASSETS_DIR, POSE_MODEL_PATH, SEGMENTER_MODEL_PATH, SETTINGS
from .garment.garment_catalog import GarmentCatalog
from .pipeline.garment_extraction_pipeline import GarmentExtractionError, GarmentExtractionPipeline
from .pipeline.realtime_tryon_pipeline import RealtimeTryOnPipeline

log = logging.getLogger("tryon")
app = FastAPI(title="Virtual Try-On Backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

# The webcam uses small OpenCV kernels alongside MediaPipe inference.
cv2.setNumThreads(1)
catalog = GarmentCatalog()
extractor = GarmentExtractionPipeline(catalog)
_extraction_lock = asyncio.Lock()  # the photo landmarker and catalog writes are shared


class SelectBody(BaseModel):
    top_id: str | None = None
    bottom_id: str | None = None


class StreamOptions(SelectBody):
    wireframe: bool = False


_legacy_selection = SelectBody()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "pose_model": POSE_MODEL_PATH.exists(),
            "segmenter_model": SEGMENTER_MODEL_PATH.exists(), "garments": len(catalog.all()),
            "renderer": "mesh_3d"}


@app.get("/garments")
def list_garments() -> dict:
    return {"garments": [g.public_dict() for g in catalog.all()]}


@app.post("/session/select")
def select(body: SelectBody) -> dict:
    global _legacy_selection
    _legacy_selection = body
    return body.model_dump()


@app.post("/garments/extract")
async def extract(file: UploadFile = File(...), category: str = Form("top"), name: str = Form(""),
                  source: str = Form("person")) -> dict:
    payload = await file.read()
    # Read EXIF orientation for camera photos and retain alpha for product artwork.
    flags = (cv2.IMREAD_UNCHANGED if source == "product" and not payload.startswith(b"\xff\xd8")
             else cv2.IMREAD_COLOR)
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), flags) if payload else None
    if image is None:
        raise HTTPException(400, "Could not decode the image.")
    async with _extraction_lock:
        try:
            garment = await asyncio.to_thread(extractor.run, image, category, name, source=source)
        except GarmentExtractionError as exc:
            raise HTTPException(422, str(exc)) from exc
    return garment.public_dict()


@app.delete("/garments/{garment_id}")
async def delete_garment(garment_id: str) -> dict:
    async with _extraction_lock:
        if not await asyncio.to_thread(catalog.delete_user_garment, garment_id):
            raise HTTPException(404, "Garment not found or not deletable.")
    return {"deleted": garment_id}


def _render_jpeg(pipeline: RealtimeTryOnPipeline, payload: bytes,
                 options: StreamOptions) -> bytes | None:
    if not payload:
        return None
    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    out = pipeline.process(frame, options.top_id, options.bottom_id, wireframe=options.wireframe)
    ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return jpg.tobytes() if ok else None


@app.websocket("/ws/tryon")
async def tryon_socket(ws: WebSocket) -> None:
    await ws.accept()
    pipeline = None
    options = None
    try:
        pipeline = await asyncio.to_thread(RealtimeTryOnPipeline, catalog)
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") is not None:
                try:
                    options = StreamOptions.model_validate_json(message["text"])
                except ValueError:
                    await ws.send_text(json.dumps({"error": "Invalid try-on options."}))
                continue
            selection = options if options is not None else StreamOptions(**_legacy_selection.model_dump())
            response = await asyncio.to_thread(_render_jpeg, pipeline, message["bytes"], selection)
            if response is None:
                await ws.close(code=1003, reason="Expected a JPEG frame.")
                break
            await ws.send_bytes(response)
    except WebSocketDisconnect:
        log.info("client disconnected")
    finally:
        if pipeline is not None:
            await asyncio.to_thread(pipeline.close)
