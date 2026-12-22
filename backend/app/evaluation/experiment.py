"""Single-user recorder. No public experiment files until a session ends."""
import csv
from dataclasses import asdict
from datetime import datetime
import io
import json
import logging
import os
from pathlib import Path
from queue import Queue
import tempfile
from threading import Thread
import time
import zlib

import cv2
import numpy as np

from ..config import BACKEND_ROOT, SETTINGS, POSE_MODEL_PATH
from ..algorithms.book_ch06_recognition.pose_estimation import POSE_CONNECTIONS

log = logging.getLogger("uvicorn.error")
MODE = os.getenv("TRYON_MODE", "normal").strip().lower()
if MODE not in ("normal", "full_debug"):
    raise ValueError("TRYON_MODE must be normal or full_debug")


def landmarks(pose):
    if pose is None:
        return {}
    return {k: [*map(float, xy), float(pose.visibility.get(k, 0)),
                *map(float, pose.world.get(k, ()))] for k, xy in pose.points.items()}


def skeleton(img, points):
    out = img.copy()
    xy = {k: tuple(np.rint(v[:2]).astype(int)) for k, v in points.items() if v[2] >= .25}
    for a, b in POSE_CONNECTIONS:
        if a in xy and b in xy:
            cv2.line(out, xy[a], xy[b], (0, 200, 255), 2, cv2.LINE_AA)
    for p in xy.values():
        cv2.circle(out, p, 3, (40, 245, 40), -1)
    return out


def save_image(path, image):
    ext = path.suffix
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1] if ext == ".png" else [cv2.IMWRITE_JPEG_QUALITY, 95]
    ok, data = cv2.imencode(ext, image, params)
    if not ok:
        raise OSError(str(path))
    path.write_bytes(data.tobytes())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def table(path, rows, fields):
    keys = dict.fromkeys(fields)
    for row in rows:
        keys.update(row)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def chart(path, title, xlab, ylab, pairs, scatter=False, bars=False):
    # OpenCV drawing avoids adding a plotting dependency to the server.
    im = np.full((560, 1000, 3), 250, np.uint8)
    def label(s, x, y, scale=.52):
        cv2.putText(im, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (58, 48, 39), 1, cv2.LINE_AA)
    label(title, 30, 33, .78)
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if not pairs:
        label("No eligible observations", 345, 270, .7)
    elif bars:
        peak = max(max(y for _, y in pairs), .0001)
        for i, (key, y) in enumerate(pairs):
            row = 70 + int(465*i/len(pairs))
            label(key, 15, row, .45)
            cv2.rectangle(im, (350, row-11), (350+round(520*y/peak), row), (173, 123, 35), -1)
            label(f"{y:.2f} ms", 885, row, .44)
    else:
        xmin = min(x for x, y in pairs)
        xmax = max(max(x for x, y in pairs), xmin + .001)
        ymax = max(.01, max(y for x, y in pairs)*1.05)
        label(ylab, 85, 68)
        label(xlab, 465, 540)
        for i in range(6):
            cv2.line(im, (90, 480-i*78), (940, 480-i*78), (220, 220, 220), 1)
            label(f"{ymax*i/5:.3g}", 9, 485-i*78)
            label(f"{xmin+(xmax-xmin)*i/5:.4g}", 78+i*170, 505)
        prev = None
        for x, y in pairs:
            pt = (90+round(850*(x-xmin)/(xmax-xmin)), 480-round(390*y/ymax))
            if not scatter and prev:
                cv2.line(im, prev, pt, (178, 120, 30), 2, cv2.LINE_AA)
            cv2.circle(im, pt, 3, (150, 95, 10), -1, cv2.LINE_AA)
            prev = pt
    save_image(path, im)


def unit8(a):
    return np.rint(np.clip(a, 0, 1)*255).astype(np.uint8)


class Session:
    def __init__(self, root):
        self.root = Path(root)
        self.started = datetime.now().astimezone().isoformat()
        self.queue = Queue(maxsize=4)
        self.raw = tempfile.SpooledTemporaryFile(max_size=96*1024**2)
        self.records = []
        self.errors = []
        self.worker = Thread(target=self._store, name="tryon-buffer", daemon=True)
        self.worker.start()

    def _store(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            meta, arrays = item
            try:
                buf = io.BytesIO()
                np.savez(buf, **{k: v for k, v in arrays.items() if v is not None})
                block = zlib.compress(buf.getbuffer(), 1)
                offset = self.raw.tell()
                self.raw.write(block)
                self.records.append((meta, offset, len(block)))
            except Exception as exc:
                self.errors.append(f"{meta['kind']} {meta['index']}: {exc}")
                log.exception("Full Debug buffer failure")

    def finish(self, reason):
        self.queue.put(None)
        self.worker.join()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            i = 1
            while True:
                path = self.root / f"session_{i:03d}"
                try:
                    path.mkdir()
                    break
                except FileExistsError:
                    i += 1
            log.info("Exporting %s (%s records). Please wait.", path, len(self.records))
            self.export(path, reason)
            log.info("Full Debug export finished: %s (%d errors)", path, len(self.errors))
            return path
        finally:
            self.raw.close()

    def export(self, path, reason):
        for name in ("charts", "frames", "extraction"):
            (path/name).mkdir()
        dump(path/"session_config.json", dict(mode="full_debug", started=self.started, end_reason=reason,
             settings=asdict(SETTINGS), pose_model=POSE_MODEL_PATH.name, opencv=cv2.__version__,
             extraction_parameters=dict(max_width=800, max_height=1440, grabcut_iterations={"top":3,"bottom":5},
                person_threshold=.4, repair_radius=5, alpha_band_px={"top":3,"bottom":4},
                alpha_sigma={"top":.9,"bottom":1.5}, fallback_Cr=[133,173],fallback_Cb=[77,127]),
             depth="relative surface depth in projected pixels, positive near, NaN outside. Layer order bottom then top.",
             landmark_fields=["x_px","y_px","visibility","world_x_m","world_y_m","world_z_m"],
             time_scope="backend process() only; nested timers included in parents; gaps = skipped",
             fit_proxy="fraction of pre-clip garment pixels outside person score >=0.28; no ground truth"))
        perf, fitting, extracts = [], [], []
        prev = {}
        first = last = None
        with (path/"pose_landmarks.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_id","name","x_px","y_px","visibility","world_x_m","world_y_m","world_z_m"])
            for m, offset, size in self.records:
                idx = m["index"]
                try:
                    self.raw.seek(offset)
                    with np.load(io.BytesIO(zlib.decompress(self.raw.read(size))), allow_pickle=False) as batch:
                        a = {k: batch[k] for k in batch.files}
                    if m["kind"] == "extraction":
                        folder = path/"extraction"
                        if idx > 1:
                            folder = folder/f"item_{idx:03d}"
                            folder.mkdir()
                        for key, pic in a.items():
                            save_image(folder/(key+".png"), pic)
                        if "processed" in a:
                            save_image(folder/"pose_landmarks.png", skeleton(a["processed"], m["points"]))
                        dump(folder/"metrics.json", m)
                        extracts.append({k:v for k,v in m.items() if k not in ("points","timings","anchors","polygon")}
                                         | {k+"_ms":v for k,v in m["timings"].items()})
                        continue
                    folder = path/"frames"/f"frame_{idx:06d}"
                    folder.mkdir()
                    t = m["stamp"]
                    if first is None:
                        first = t
                    fps = 1/(t-last) if last is not None and t>last else None
                    last = t
                    points = m["points"]
                    for k, values in points.items():
                        writer.writerow([idx, k, *values, *([None]*max(0,6-len(values)))])
                    motions = [np.linalg.norm(np.subtract(v[:2],prev[k][:2])) for k,v in points.items()
                               if k in prev and min(v[2],prev[k][2])>=.5 and k.endswith(("_shoulder","_hip"))]
                    prev = points
                    displacement = float(np.mean(motions)) if motions else None
                    h,w = a["output"].shape[:2]
                    empty = np.zeros((h,w),np.uint8)
                    warp = np.zeros((h,w,4),np.uint8)
                    z = np.full((h,w),np.nan,np.float32)
                    alpha = np.zeros((h,w),np.float32)
                    for cat in ("bottom","top"):
                        if cat not in a:
                            continue
                        layer = a[cat]
                        hit = layer[...,3] > 0
                        warp[hit] = layer[hit]
                        z[hit] = a[cat+"_depth"][hit] if cat+"_depth" in a else np.nan
                        alpha += (1-alpha)*(a[cat+"_alpha"]/255.)
                    z[~np.isfinite(z)] = np.nan
                    arm = a.get("arms",empty)
                    alpha *= 1-arm/255.
                    fg = warp[...,3] > 127
                    count = int(fg.sum())
                    error = float((a["person"][fg]<.28*255).mean()) if count and m.get("segmenter") else None
                    row = dict(frame_id=idx,elapsed_s=t-first, fps=fps, latency_ms=m["latency_ms"],
                               status=m["status"],torso_displacement_px=displacement,
                               **{k+"_ms":sum(v) for k,v in m["stages"].items()})
                    fit = dict(frame_id=idx,top_id=m["top_id"],bottom_id=m["bottom_id"],
                               warp_px=count,visible_px=int((alpha>.5).sum()),outside_fraction=error,
                               **m.get("angles",{}),**m["layers"])
                    m.update(performance=row, fitting=fit, depth_valid_px=int(np.isfinite(z).sum()))
                    perf.append(row)
                    fitting.append(fit)
                    for name,pic in [("01_input.jpg",a["input"]),("02_pose.png",skeleton(a["processed"],points)),
                                     ("03_person_mask.png",a.get("person",empty)),("04_garment_warp.png",warp),
                                     ("06_occlusion_mask.png",arm),("07_alpha_mask.png",unit8(alpha)),
                                     ("08_output.jpg",a["output"])]:
                        save_image(folder/name,pic)
                    np.save(folder/"05_depth.npy",z)
                    dump(folder/"metrics.json", m)
                except Exception as exc:
                    self.errors.append(f"{m['kind']} {idx}: {exc}")
                    log.exception("Record export failed")
        table(path/"performance.csv",perf,["frame_id","elapsed_s","fps","latency_ms","status"])
        table(path/"garment_fitting.csv",fitting,["frame_id","top_id","bottom_id","yaw_deg","outside_fraction"])
        table(path/"extraction"/"extraction_metrics.csv",extracts,["index","category","status"])
        times = [r["latency_ms"] for r in perf]
        stats = {k: float(np.mean([r[k] for r in perf if k in r])) for k in sorted({k for r in perf for k in r})
                 if k.endswith("_ms") and k not in ("latency_ms","fit_and_blend_ms","pose_ms")}
        charts = path/"charts"
        for name,title,field,unit in [
            ("fps_over_time","Backend processing cadence","fps","frames/s"),
            ("processing_latency","Processing time per frame","latency_ms","ms"),
            ("landmark_stability","Torso displacement (includes real motion)","torso_displacement_px","pixels/frame")]:
            chart(charts/(name+".png"),title,"Time (s)",unit,[(r["elapsed_s"],r[field]) for r in perf])
        chart(charts/"yaw_vs_fitting_error.png","Mask spill proxy vs yaw (no ground truth)","Yaw (deg)","Fraction",
              [(r.get("yaw_deg"),r["outside_fraction"]) for r in fitting],scatter=True)
        chart(charts/"algorithm_breakdown.png","Mean per active frame (timers may overlap)","","",
              sorted(stats.items(),key=lambda x:-x[1]),bars=True)
        dump(path/"summary.json",dict(frames=len(perf),extractions=len(extracts),errors=self.errors,
            complete=not self.errors,
            layer_counts={cat:{"requested":sum(bool(r[cat+"_id"]) for r in fitting),
                               "rendered":sum(bool(r.get(cat)) for r in fitting)} for cat in ("top","bottom")},
            mean_fps=(len(perf)-1)/(last-first) if len(perf)>1 and last>first else None,
            latency_ms={f"p{p}":float(np.percentile(times,p)) for p in (50,95)} if times else {},
            mean_stage_ms=stats,counts={s:sum(r["status"]==s for r in perf) for s in {r["status"] for r in perf}}))


class Recorder:
    def __init__(self, mode=MODE, root=BACKEND_ROOT/"experiments"):
        self.enabled = mode == "full_debug"
        self.root = root
        self.session = None
        self.counts = {}

    def push(self, kind, meta, arrays):
        if not self.enabled:
            return
        if self.session is None:
            self.session = Session(self.root)
            self.counts = {}
        self.counts[kind] = self.counts.get(kind,0)+1
        meta.update(kind=kind,index=self.counts[kind])
        self.session.queue.put((meta,arrays))

    def detach(self):
        session, self.session = self.session, None
        return session

    def process(self, pipeline, image):
        if not self.enabled:
            return pipeline.process(image)
        m = dict(top_id=pipeline.top_id,bottom_id=pipeline.bottom_id,stages={},layers={},points={},
                 stamp=time.perf_counter(),timestamp=datetime.now().astimezone().isoformat())
        a = {"input":image}
        pipeline.trace = (m,a)
        pipeline.timer.events = m["stages"]
        try:
            out = pipeline.process(image)
        finally:
            pipeline.trace = None
            pipeline.timer.events = None
        m["latency_ms"] = (time.perf_counter()-m["stamp"])*1000
        for part in ("top","bottom"):
            if m[part+"_id"]:
                m["layers"].setdefault(part,False)
        m["status"] = ("idle" if not (m["top_id"] or m["bottom_id"]) else "no_pose" if not m["points"]
                       else "rendered" if all(m["layers"].values()) else
                       "partial" if any(m["layers"].values()) else "no_layer")
        a["output"] = out
        a.setdefault("processed",out)
        self.push("frame",m,a)
        return out

    def extract(self, pipeline, image, category, name):
        if not self.enabled:
            return pipeline.run(image,category,name)
        m = dict(category=category,status="failed",timings={},input_width=image.shape[1],input_height=image.shape[0],timestamp=datetime.now().astimezone().isoformat())
        a = {"original":image}
        start = time.perf_counter()
        try:
            garment, d = pipeline.run(image,category,name,return_debug=True)
            components = cv2.connectedComponents((d["grabcut"]>0).astype(np.uint8))[0]-1
            m.update(processed_width=d["image"].shape[1],processed_height=d["image"].shape[0],
                     grabcut_components=components,initial_fg_px=int(np.count_nonzero(d["init"]&1)),
                     status="ok",garment_id=garment.id,anchors=garment.anchors,points=landmarks(d["pose"]),
                     polygon=d["polygon"].tolist(),timings=d["timings"],iterations=3 if category=="top" else 5,
                     mask_px=int(np.count_nonzero(d["mask"])),skin_px=int(np.count_nonzero(d["skin"])),
                     grabcut_px=int(np.count_nonzero(d["grabcut"])),repair_px=int(np.count_nonzero(d["occluded"])),
                     parser_used=d["labels"] is not None)
            a.update(processed=d["image"],skin_mask=d["skin"],grabcut_init=d["init"]*85,
                     grabcut_mask=d["grabcut"],refined_mask=d["mask"],extracted_garment=d["canonical"],
                     alpha=unit8(d["alpha"]),inpainted=d["filled"],repair_mask=d["occluded"],
                     person_mask=unit8(d["person"]) if d["person"] is not None else None,labels=d["labels"])
            return garment
        except Exception as exc:
            m.update(error=str(exc),timings=pipeline.timer.report())
            raise
        finally:
            m["total_ms"]=(time.perf_counter()-start)*1000
            self.push("extraction",m,a)
