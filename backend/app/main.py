"""FastAPI server: REST for the wardrobe + WebSocket for the realtime try-on stream.

Run:  cd backend && python run.py
Endpoints:
  GET    /health
  GET    /garments
  POST   /session/select       {"top_id": "...", "bottom_id": "..."}
  POST   /garments/extract     multipart: file, category, name
  DELETE /garments/{id}
  WS     /ws/tryon             client sends JPEG bytes, server replies with JPEG bytes
"""
from __future__ import annotations

import asyncio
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

catalog = GarmentCatalog()
realtime = RealtimeTryOnPipeline(catalog)
extractor = GarmentExtractionPipeline(catalog)
_lock = asyncio.Lock()  # one heavy job at a time on a laptop


class SelectBody(BaseModel):
    top_id: str | None = None
    bottom_id: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "pose_model": POSE_MODEL_PATH.exists(),
            "segmenter_model": SEGMENTER_MODEL_PATH.exists(), "garments": len(catalog.all())}


@app.get("/garments")
def list_garments() -> dict:
    return {"garments": [g.public_dict() for g in catalog.all()]}


@app.post("/session/select")
def select(body: SelectBody) -> dict:
    realtime.select(body.top_id, body.bottom_id)
    return {"top_id": realtime.top_id, "bottom_id": realtime.bottom_id}


@app.post("/garments/extract")
async def extract(file: UploadFile = File(...), category: str = Form("top"), name: str = Form("")) -> dict:
    data = np.frombuffer(await file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not decode the image.")
    async with _lock:
        try:
            garment = await asyncio.to_thread(extractor.run, image, category, name)
        except GarmentExtractionError as exc:
            raise HTTPException(422, str(exc)) from exc
    return garment.public_dict()


@app.delete("/garments/{garment_id}")
def delete_garment(garment_id: str) -> dict:
    if not catalog.delete_user_garment(garment_id):
        raise HTTPException(404, "Garment not found or not deletable.")
    return {"deleted": garment_id}


@app.websocket("/ws/tryon")
async def tryon_socket(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            payload = await ws.receive_bytes()
            frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            async with _lock:
                out = await asyncio.to_thread(realtime.process, frame)
            ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                await ws.send_bytes(jpg.tobytes())
    except WebSocketDisconnect:
        log.info("client disconnected")
