"""
File: alpr.py
Fast ALPR core with independent detection and OCR workers.

OPTIMIZATIONS:
- Accepts RGB inputs from the UI.
- Converts to BGR ONLY when creating crops for the OCR engine (which requires BGR for JPEG encoding).
- Robust error handling for YOLO threads.
"""

from __future__ import annotations
import threading, queue, time, os
from typing import List, Tuple, Optional
import cv2
import numpy as np
from ultralytics import YOLO
from plate_ocr import recognise_plate_text

# Limit PyTorch threads for Pi performance
try:
    import torch
    torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "2"))))
except Exception:
    pass

# ========== Shared state ==========
latest_detections: List[Tuple[int, int, int, int, float, Optional[str]]] = []
latest_plate_text: str = ""
ocr_pending: bool = False

# Lock-on info for UI styling
lock_box: Optional[Tuple[int, int, int, int]] = None
lock_time: float = 0.0

# Thread locks
detections_lock = threading.Lock()
plate_lock = threading.Lock()
pending_lock = threading.Lock()
lockinfo_lock = threading.Lock()

# ========== Utils ==========
def _expand(x1: int, y1: int, x2: int, y2: int, W: int, H: int, pad: int = 10):
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(W - 1, x2 + pad),
        min(H - 1, y2 + pad),
    )

def _align32(n: int) -> int:
    return ((n + 31) // 32) * 32

def _set_ocr_pending(flag: bool):
    global ocr_pending
    with pending_lock:
        ocr_pending = flag

# ========== OCR worker ==========
def ocr_thread_func(stop_evt: threading.Event, ocr_q: "queue.Queue[Optional[Tuple]]", votes_required: int = 2):
    """
    Consumes (crop_bgr, ts, box) from queue.
    Expects BGR crops because plate_ocr.py uses cv2.imencode which expects BGR.
    """
    global latest_plate_text, lock_box, lock_time
    last_txt = ""
    vote = 0

    while not stop_evt.is_set():
        try:
            item = ocr_q.get(timeout=0.25)
        except queue.Empty:
            continue

        if item is None:
            last_txt, vote = "", 0
            _set_ocr_pending(False)
            continue

        if len(item) == 3:
            crop_bgr, _ts, box = item
        else:
            crop_bgr, _ts = item
            box = None

        txt = recognise_plate_text(crop_bgr) or ""
        if not txt:
            last_txt, vote = "", 0
            _set_ocr_pending(False)
            continue

        if txt == last_txt:
            vote += 1
        else:
            last_txt = txt
            vote = 1

        if vote >= votes_required:
            with plate_lock:
                latest_plate_text = txt
            if box:
                with lockinfo_lock:
                    lock_box = box
                    lock_time = time.time()
            last_txt, vote = "", 0
            _set_ocr_pending(False)

# ========== Detection worker ==========
def detection_thread_func(
    stop_evt: threading.Event,
    frame_q: "queue.Queue",
    model: YOLO,
    *,
    conf_th: float = 0.25,
    ocr_hz: float = 3.0,
    detect_max_side: int = 384,
    ocr_q: Optional["queue.Queue"] = None,
):
    """
    Pulls RGB frames from `frame_q`. 
    YOLO runs on RGB (or BGR, it handles both, but we pass RGB for consistency).
    IMPORTANT: Converts crop to BGR before sending to OCR queue.
    """
    last_ocr_sent = 0.0

    while not stop_evt.is_set():
        try:
            frame_rgb = frame_q.get(timeout=0.5)
        except queue.Empty:
            continue

        # Work on a local copy to avoid modifying shared memory
        # Although UI passes a copy, it's good practice.
        rgb_local = np.array(frame_rgb, copy=False)
        H_full, W_full = rgb_local.shape[:2]

        # YOLO works fine with RGB. Resize for speed.
        # Calculate scale manually
        m = max(H_full, W_full)
        scale = 1.0
        if m > detect_max_side:
            scale = detect_max_side / float(m)
            new_w = int(W_full * scale)
            new_h = int(H_full * scale)
            img_small = cv2.resize(rgb_local, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img_small = rgb_local
        
        h_s, w_s = img_small.shape[:2]
        imgsz_hw = [_align32(h_s), _align32(w_s)]

        try:
            results = model(img_small, imgsz=imgsz_hw, conf=conf_th, verbose=False)[0]
        except Exception as e:
            print(f"[ALPR] Inference error: {e}")
            continue

        boxes_out: List[Tuple[int, int, int, int, float, Optional[str]]] = []
        
        # Parse results
        if results.boxes:
            for det in results.boxes:
                conf = float(det.conf[0])
                if conf < conf_th: continue
                
                x1s, y1s, x2s, y2s = det.xyxy[0].cpu().numpy().tolist()
                
                # Upscale coordinates back to full resolution
                sx = 1.0 / scale
                sy = 1.0 / scale
                
                x1 = max(0, min(W_full - 1, int(x1s * sx)))
                y1 = max(0, min(H_full - 1, int(y1s * sy)))
                x2 = max(0, min(W_full - 1, int(x2s * sx)))
                y2 = max(0, min(H_full - 1, int(y2s * sy)))

                # Check for class labels (direct text detection)
                label_txt = None
                try:
                    cls = int(det.cls[0])
                    name = results.names.get(cls, "")
                    if name and name.lower().startswith("plate_"):
                        label_txt = name.split("_", 1)[1].strip()
                except:
                    label_txt = None
                
                boxes_out.append((x1, y1, x2, y2, conf, label_txt))

        with detections_lock:
            latest_detections[:] = boxes_out

        if not boxes_out:
            if ocr_q:
                try: ocr_q.put_nowait(None)
                except queue.Full: pass
            continue

        # Immediate update if YOLO found text directly
        direct = next((b for b in boxes_out if b[5]), None)
        if direct and direct[5]:
            with plate_lock:
                if direct[5] != latest_plate_text:
                    latest_plate_text = direct[5]
            with lockinfo_lock:
                lock_box = (direct[0], direct[1], direct[2], direct[3])
                lock_time = time.time()
            _set_ocr_pending(False)
            continue

        # Queue crop for GPT-4 OCR
        now = time.time()
        if ocr_q is not None and (now - last_ocr_sent) >= (1.0 / max(1e-3, ocr_hz)):
            # Pick best box (highest confidence)
            x1, y1, x2, y2, _, _ = max(boxes_out, key=lambda b: b[4])
            xe1, ye1, xe2, ye2 = _expand(x1, y1, x2, y2, W_full, H_full, pad=8)
            
            # Crop from RGB image
            crop_rgb = rgb_local[ye1:ye2, xe1:xe2]
            
            # CONVERT TO BGR for the OCR module
            crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            
            placed = False
            while not placed and not stop_evt.is_set():
                try:
                    ocr_q.put_nowait((crop_bgr, now, (x1, y1, x2, y2)))
                    placed = True
                except queue.Full:
                    try: ocr_q.get_nowait()
                    except queue.Empty: pass
            
            if placed:
                last_ocr_sent = now
                _set_ocr_pending(True)

def create_model(pt_path: str = "license_plate_detector.pt") -> YOLO:
    model = YOLO(pt_path)
    try:
        model.fuse()
    except:
        pass
    return model

