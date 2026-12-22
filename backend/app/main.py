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
from contextlib import asynccontextmanager
import logging
from fastapi import Request
from .evaluation.experiment import Recorder, MODE
from .evaluation.client_exit import ClientExit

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


@asynccontextmanager
async def lifespan(_app):
    global extractor, realtime
    if realtime is None:
        extractor = GarmentExtractionPipeline(catalog)
        realtime = RealtimeTryOnPipeline(catalog, parser=extractor._parser)
    try:
        yield
    finally:
        await _client.close()
        _finish("server_shutdown")
        if _exports:
            await asyncio.gather(*list(_exports), return_exceptions=True)
        # Explicitly release MediaPipe graphs before Python tears down its threads.
        for task in (realtime._pose, realtime._segmenter, extractor._pose,
                     extractor._segmenter, extractor._parser):
            if task is not None:
                task.close()
        realtime = extractor = None


app = FastAPI(title="Virtual Try-On Backend", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

catalog = GarmentCatalog()
extractor = GarmentExtractionPipeline(catalog)
realtime = RealtimeTryOnPipeline(catalog, parser=extractor._parser)
_lock = asyncio.Lock()  # one heavy job at a time on a laptop


_rec = Recorder()
_client = ClientExit()
_connections = 0
_exports = set()


def _finish(reason):
    session = _rec.detach()
    if session is None:
        return
    async def write():
        try:
            await asyncio.to_thread(session.finish,reason)
        except Exception:
            logging.getLogger("uvicorn.error").exception("Debug export failed")
    task = asyncio.create_task(write())
    _exports.add(task)
    task.add_done_callback(_exports.discard)


async def _closed():
    async with _lock:
        _finish("desktop_exit")


class SelectBody(BaseModel):
    top_id: str | None = None
    bottom_id: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "pose_model": POSE_MODEL_PATH.exists(),
            "segmenter_model": SEGMENTER_MODEL_PATH.exists(), "garments": len(catalog.all()),
            "clothes_parser": extractor._parser.available,
            "mirrored_preview": SETTINGS.mirrored_preview, "live_detail": SETTINGS.live_detail,
            "top_renderer": "elliptical_3d", "mode": MODE, "desktop_watch": _client.active,
            "exporting": bool(_exports)}


@app.get("/garments")
def list_garments() -> dict:
    return {"garments": [g.public_dict() for g in catalog.all()]}


@app.post("/session/select")
async def select(body: SelectBody) -> dict:
    async with _lock:
        realtime.select(body.top_id, body.bottom_id)
    return {"top_id": realtime.top_id, "bottom_id": realtime.bottom_id}


@app.post("/garments/extract")
async def extract(request: Request, file: UploadFile = File(...), category: str = Form("top"), name: str = Form("")) -> dict:
    data = np.frombuffer(await file.read(), np.uint8)
    try:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(400, "Could not decode the image.")
    async with _lock:
        try:
            if _rec.enabled:
                await _client.attach(request.client, _closed)
            garment = await asyncio.to_thread(_rec.extract, extractor, image, category, name)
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
    global _connections
    await ws.accept()
    async with _lock:
        if _rec.enabled:
            await _client.attach(ws.client, _closed)
        _connections += 1
        realtime.reset_tracking()
    try:
        while True:
            payload = await ws.receive_bytes()
            try:
                frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR) if payload else None
            except cv2.error:
                frame = None
            if frame is None:
                await ws.close(code=1003, reason="Expected an encoded camera frame")
                return
            async with _lock:
                out = await asyncio.to_thread(_rec.process, realtime, frame)
            ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                await ws.send_bytes(jpg.tobytes())
    except WebSocketDisconnect:
        log.info("client disconnected")
    finally:
        async with _lock:
            _connections -= 1
            if not _connections and not _client.active:
                _finish("stream_closed")
