"""
File: touchscreenUI.py
Target: Raspberry Pi 4B (64-bit Debian Bookworm)

Purpose
-------
Touchscreen Tk UI that shows the live camera feed, draws HUD boxes, and handles
score controls.

UI FIXES:
- "Sticky Button" Fix: Replaced standard button highlighting with a manual 
  animation system (`animate_and_execute`).
- Visual Feedback: Buttons now flash a lighter shade of their own color for 100ms
  when pressed, then revert immediately. This provides clear tactile feedback
  without the button getting stuck in a "hover" state.
"""

from __future__ import annotations

__all__ = ["launch_ui"]

import tkinter as tk
import threading, queue, time, os, logging
from typing import Optional, Tuple, List
from datetime import datetime

from picamera2 import Picamera2
from PIL import Image, ImageTk
import cv2
import numpy as np

import db
import alpr

# Setup local logger
logger = logging.getLogger(__name__)

# ------------- Colors in **RGB** (PIL/Tkinter friendly) -------------
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
TARGET_RED = (255, 0, 0)
TARGET_GREEN = (0, 255, 0)

# UI Colors (Normal vs Flash)
COL_RED_NORMAL = "#D32F2F"
COL_RED_FLASH  = "#EF5350" # Lighter Red

COL_GREEN_NORMAL = "#388E3C"
COL_GREEN_FLASH  = "#66BB6A" # Lighter Green

COL_GREY_NORMAL = "#424242"
COL_GREY_FLASH  = "#757575" # Lighter Grey

COL_BLUE_NORMAL = "#1565C0"
COL_BLUE_FLASH  = "#42A5F5" # Lighter Blue

# ------------- Drawing helpers (operate on RGB images) -------------

def draw_dynamic_label(img_rgb, text: str, box: Tuple[int, int, int, int], 
                       color: Tuple[int, int, int]):
    """
    Draws a 'techy' HUD label centered on the top of the bounding box.
    """
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    
    # 1. Dynamic Scaling
    raw_scale = box_w / 280.0
    scale = max(0.5, min(1.2, raw_scale))
    font_thickness = max(1, int(scale * 2))
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, font_thickness)
    
    # 2. Dynamic Centering
    center_x = x1 + (box_w // 2)
    text_x = int(center_x - (tw / 2))
    
    # 3. Vertical Positioning
    text_y = y1 - 8
    padding = 4
    box_h = th + (padding * 2)
    if (text_y - box_h) < 0:
        text_y = y1 + th + 12 

    # 4. Draw Label
    cv2.rectangle(img_rgb, 
                  (text_x - padding - 4, text_y - th - padding - 2), 
                  (text_x + tw + padding + 4, text_y + padding), 
                  BLACK, thickness=cv2.FILLED)
    
    cv2.rectangle(img_rgb, 
                  (text_x - padding - 4, text_y - th - padding - 2), 
                  (text_x + tw + padding + 4, text_y + padding), 
                  color, thickness=1)
    
    cv2.putText(img_rgb, text, (text_x, text_y), font, scale, WHITE, font_thickness, lineType=cv2.LINE_AA)

def put_text_static(img_rgb, text: str, org: Tuple[int, int], scale=0.8, thickness=2):
    """Standard helper for static UI elements (FPS, Plate Text)."""
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img_rgb, (x - 4, y - th - 6), (x + tw + 4, y + 6), BLACK, thickness=cv2.FILLED)
    cv2.putText(img_rgb, text, (x, y), font, scale, WHITE, thickness, lineType=cv2.LINE_AA)

def try_put_latest(q: "queue.Queue", item):
    """Keep only the newest item in a bounded queue."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass

def draw_target_box(img_rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                    color: Tuple[int, int, int], thickness: int = 3, corner: int = 15,
                    crosshair: bool = True):
    """HUD-style rectangle with thicker corner ticks."""
    cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, thickness=max(1, thickness-1), lineType=cv2.LINE_AA)
    
    c = corner
    t = thickness + 1 
    
    cv2.line(img_rgb, (x1, y1), (x1 + c, y1), color, t, cv2.LINE_AA)
    cv2.line(img_rgb, (x1, y1), (x1, y1 + c), color, t, cv2.LINE_AA)
    cv2.line(img_rgb, (x2, y1), (x2 - c, y1), color, t, cv2.LINE_AA)
    cv2.line(img_rgb, (x2, y1), (x2, y1 + c), color, t, cv2.LINE_AA)
    cv2.line(img_rgb, (x1, y2), (x1 + c, y2), color, t, cv2.LINE_AA)
    cv2.line(img_rgb, (x1, y2), (x1, y2 - c), color, t, cv2.LINE_AA)
    cv2.line(img_rgb, (x2, y2), (x2 - c, y2), color, t, cv2.LINE_AA)
    cv2.line(img_rgb, (x2, y2), (x2, y2 - c), color, t, cv2.LINE_AA)
    
    if crosshair:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        gap = 5
        len_ = 12
        cv2.line(img_rgb, (cx - len_, cy), (cx - gap, cy), color, 1, cv2.LINE_AA)
        cv2.line(img_rgb, (cx + gap, cy), (cx + len_, cy), color, 1, cv2.LINE_AA)
        cv2.line(img_rgb, (cx, cy - len_), (cx, cy - gap), color, 1, cv2.LINE_AA)
        cv2.line(img_rgb, (cx, cy + gap), (cx, cy + len_), color, 1, cv2.LINE_AA)

def draw_scanline(img_rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                  color: Tuple[int, int, int], speed_px_s: float = 140.0):
    """Animated horizontal scanline across the active box."""
    h = max(0, y2 - y1 - 4)
    if h <= 0:
        return
    t = time.time()
    offset = int((t * speed_px_s) % h) + 2
    y = y1 + offset
    cv2.line(img_rgb, (x1 + 4, y), (x2 - 4, y), color, 2, cv2.LINE_AA)
    if y - 2 > y1:
        cv2.line(img_rgb, (x1 + 8, y-2), (x2 - 8, y-2), color, 1, cv2.LINE_AA)

# ------------- Utilities -------------
def _lerp(a: int, b: int, t: float) -> int:
    return int(a + (b - a) * t)

def score_to_color(s: float) -> str:
    """Return a Tk hex color (green->yellow->red) for score 0..10."""
    s = min(max(s, 0.0), 10.0)
    if s <= 5.0:
        r, g, b = (255, _lerp(0, 255, s/5.0), 0)
    else:
        r, g, b = (_lerp(255, 0, (s-5.0)/5.0), 255, 0)
    return f"#{r:02x}{g:02x}{b:02x}"

def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aarea = (ax2 - ax1) * (ay2 - ay1)
    barea = (bx2 - bx1) * (by2 - by1)
    return inter / float(max(1, aarea + barea - inter))

# ------------- UI entry point (EXPORTED) -------------
def launch_ui(conn):
    """
    Launch the fullscreen Tkinter UI.
    """
    logger.info("Initializing Tkinter UI...")
    root = tk.Tk()
    root.title("RoadRageRep")
    root.attributes("-fullscreen", True)

    # --- Layout Configuration ---
    W, H = 800, 480
    TOP_H = 60
    BOT_H = 60   
    SIDE_W = 120 

    root.geometry(f"{W}x{H}")
    root.configure(bg="#121212")

    # State for Layout: "horizontal" or "vertical"
    layout_mode = "horizontal"
    
    # Containers
    feed_frame = tk.Frame(root, bg="black")
    feed_label = tk.Label(feed_frame, bg="black")
    feed_label.pack(fill=tk.BOTH, expand=True)

    top_bar = tk.Frame(root, bg="#121212")
    top_bar.place(x=0, y=0, width=W, height=TOP_H)

    current_plate: Optional[str] = None

    # --- Animation Helper ---
    def animate_and_execute(btn: tk.Button, normal_color: str, flash_color: str, func, *args):
        """
        Manually flashes the button background to 'flash_color' then 
        reverts it to 'normal_color' after 100ms.
        This bypasses the system's 'active' state which causes sticky buttons on touchscreens.
        """
        # 1. Set Flash Color immediately
        btn.config(bg=flash_color, activebackground=flash_color)
        
        # 2. Define the reversion logic
        def revert():
            # If it's the score button, its color might change dynamically by the func,
            # so we only revert if it wasn't supposed to change.
            # But for static buttons, this is perfect.
            if btn != score_btn:
                btn.config(bg=normal_color, activebackground=normal_color)
            else:
                # For score button, we just let the async function update the final color
                # or revert to current if nothing changed.
                pass
            
            # Clear focus to remove any residual system highlighting
            root.focus_set()

        # 3. Schedule revert and Execute logic
        root.after(100, revert)
        func(*args)


    # --- DB helpers ---
    def _pull_score_async(plate: str):
        def worker():
            s = db.get_vehicle_ratings(conn, plate)
            if s is None:
                db.insert_new_id(conn, plate)
                s = 7.0
            # Update button color dynamically
            c = score_to_color(s)
            root.after(0, lambda: score_btn.config(
                text=f"{s:.1f}", 
                bg=c,
                activebackground=c # Keep active color synced
            ))
        threading.Thread(target=worker, daemon=True).start()

    def _bump_score(delta: float):
        nonlocal current_plate
        try:
            cur = float(score_btn.cget("text"))
        except ValueError:
            cur = 0.0
        new = max(0.0, min(10.0, cur + delta))
        
        if current_plate:
            threading.Thread(target=db.update_vehicle_score, args=(conn, current_plate, new), daemon=True).start()
        
        c = score_to_color(new)
        # We set the new color immediately here
        score_btn.config(text=f"{new:.1f}", bg=c, activebackground=c)

    # --- Control Buttons ---
    
    # Minus Button (Red)
    btn_minus = tk.Button(
        root, text="-", 
        bg=COL_RED_NORMAL, activebackground=COL_RED_NORMAL, # No hover change
        fg="black", font=("Arial", 16, "bold"),
        relief="solid", bd=2, highlightbackground="white", takefocus=False
    )
    # Attach animated command
    btn_minus.config(command=lambda: animate_and_execute(
        btn_minus, COL_RED_NORMAL, COL_RED_FLASH, _bump_score, -0.5
    ))
    
    # Plus Button (Green)
    btn_plus = tk.Button(
        root, text="+", 
        bg=COL_GREEN_NORMAL, activebackground=COL_GREEN_NORMAL, # No hover change
        fg="black", font=("Arial", 16, "bold"),
        relief="solid", bd=2, highlightbackground="white", takefocus=False
    )
    # Attach animated command
    btn_plus.config(command=lambda: animate_and_execute(
        btn_plus, COL_GREEN_NORMAL, COL_GREEN_FLASH, _bump_score, 0.5
    ))

    # --- Layout Engine ---
    current_feed_dim = (W, H - TOP_H - BOT_H) 

    def apply_layout():
        nonlocal current_feed_dim
        if layout_mode == "horizontal":
            feed_h = H - TOP_H - BOT_H
            feed_frame.place(x=0, y=TOP_H, width=W, height=feed_h)
            btn_w = W / 2
            btn_minus.place(x=0, y=H - BOT_H, width=btn_w, height=BOT_H)
            btn_plus.place(x=btn_w, y=H - BOT_H, width=btn_w, height=BOT_H)
            current_feed_dim = (W, feed_h)
        else:
            feed_w = W - SIDE_W
            feed_h = H - TOP_H
            feed_frame.place(x=SIDE_W, y=TOP_H, width=feed_w, height=feed_h)
            btn_h = feed_h / 2
            btn_plus.place(x=0, y=TOP_H, width=SIDE_W, height=btn_h)
            btn_minus.place(x=0, y=TOP_H + btn_h, width=SIDE_W, height=btn_h)
            current_feed_dim = (int(feed_w), int(feed_h))

    def toggle_layout():
        nonlocal layout_mode
        layout_mode = "vertical" if layout_mode == "horizontal" else "horizontal"
        apply_layout()

    # --- Top Bar Elements ---
    layout_btn = tk.Button(
        top_bar, text="Layout", 
        bg=COL_GREY_NORMAL, activebackground=COL_GREY_NORMAL,
        fg="white", font=("Arial", 8),
        relief="raised", takefocus=False
    )
    layout_btn.config(command=lambda: animate_and_execute(
        layout_btn, COL_GREY_NORMAL, COL_GREY_FLASH, toggle_layout
    ))
    layout_btn.place(x=5, y=5, width=50, height=TOP_H - 10)

    # Score Button
    # This needs a slightly custom wrapper because its "Normal" color changes
    score_btn = tk.Button(
        top_bar, text="--.-", 
        bg=COL_BLUE_NORMAL, activebackground=COL_BLUE_NORMAL,
        fg="black", font=("Arial", 12, "bold"),
        relief="solid", bd=2, highlightbackground="white", takefocus=False
    )
    
    def on_score_click():
        if not current_plate: return
        # Manually flash White to indicate "Refresh Request"
        current_bg = score_btn.cget("bg")
        score_btn.config(bg="white", activebackground="white")
        
        # Run async fetch
        _pull_score_async(current_plate)
        
        # We don't need to manually revert color here, because 
        # _pull_score_async will set the correct color when it finishes.
        # But we do need to clear focus.
        root.after(100, lambda: root.focus_set())

    score_btn.config(command=on_score_click)
    score_btn.place(relx=0.5, rely=0.0, anchor="n", width=150, height=TOP_H-4)

    stop_evt = threading.Event()

    def safe_exit():
        stop_evt.set()
        root.destroy()

    # Exit Button
    exit_btn = tk.Button(
        top_bar, text="X", 
        bg=COL_RED_NORMAL, activebackground=COL_RED_NORMAL,
        fg="black", font=("Arial", 12, "bold"),
        relief="flat", takefocus=False
    )
    exit_btn.config(command=lambda: animate_and_execute(
        exit_btn, COL_RED_NORMAL, COL_RED_FLASH, safe_exit
    ))
    exit_btn.place(relx=1.0, rely=0.0, anchor="ne", x=-5, y=2)

    rec_canvas_size = 18
    rec_canvas = tk.Canvas(top_bar, width=rec_canvas_size, height=rec_canvas_size,
                           highlightthickness=0, bg="#121212", bd=0)
    rec_canvas.place(relx=1.0, rely=0.0, anchor="ne", x=-60, y=6)
    
    dot = rec_canvas.create_oval(2, 2, rec_canvas_size-2, rec_canvas_size-2, fill="#9E0000", outline="")
    rec_label = tk.Label(top_bar, text="REC", fg="#B71C1C", bg="#121212", font=("Arial", 8, "bold"))
    rec_label.place(relx=1.0, rely=0.0, anchor="ne", x=-83, y=8)

    def _animate_rec():
        if stop_evt.is_set(): return
        current = rec_canvas.itemcget(dot, "fill")
        is_bright = (current == "#FF0000")
        new_fill = "#9E0000" if is_bright else "#FF0000"
        new_fg = "#B71C1C" if is_bright else "#FF5252"
        rec_canvas.itemconfig(dot, fill=new_fill)
        rec_label.config(fg=new_fg)
        root.after(500, _animate_rec)

    apply_layout()

    # --- Camera + ML Setup ---
    logger.info("Loading YOLO model...")
    model = alpr.create_model("license_plate_detector.pt")
    picam = Picamera2()
    DEFAULT_FEED_H = H - TOP_H - BOT_H
    
    try:
        cfg = picam.create_preview_configuration(main={"size": (W, DEFAULT_FEED_H), "format": "RGB888"})
        picam.configure(cfg)
    except Exception:
        try:
            cfg = picam.create_preview_configuration(main={"size": (W, DEFAULT_FEED_H)})
            picam.configure(cfg)
        except Exception as e2:
            logger.error(f"FATAL: Camera error: {e2}")
            return

    picam.start()

    # --- Recording ---
    os.makedirs("localsave", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join("localsave", f"RoadRageRep_{ts}.mp4")
    
    video_writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, DEFAULT_FEED_H))
    _animate_rec()

    det_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
    ocr_q: "queue.Queue" = queue.Queue(maxsize=1)

    threading.Thread(
        target=alpr.detection_thread_func,
        args=(stop_evt, det_q, model),
        kwargs=dict(conf_th=0.25, ocr_hz=3.0, detect_max_side=384, ocr_q=ocr_q),
        daemon=True
    ).start()

    threading.Thread(
        target=alpr.ocr_thread_func,
        args=(stop_evt, ocr_q),
        kwargs=dict(votes_required=2),
        daemon=True
    ).start()

    last_det_time = time.time()

    def _refresh():
        nonlocal current_plate, last_det_time
        
        try:
            frame_bgr = picam.capture_array()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            if video_writer is not None:
                try:
                    if frame_bgr.shape[1] != W or frame_bgr.shape[0] != DEFAULT_FEED_H:
                        frame_bgr_to_write = cv2.resize(frame_bgr, (W, DEFAULT_FEED_H))
                    else:
                        frame_bgr_to_write = frame_bgr
                    video_writer.write(frame_bgr_to_write)
                except Exception: pass

            try_put_latest(det_q, frame_rgb.copy())

            with alpr.detections_lock:
                boxes = list(alpr.latest_detections)
            
            if boxes:
                last_det_time = time.time()

            with alpr.pending_lock:
                pending = alpr.ocr_pending
            with alpr.plate_lock:
                plate = alpr.latest_plate_text
            with alpr.lockinfo_lock:
                locked_box = alpr.lock_box
                locked_time = alpr.lock_time

            now = time.time()
            LOCK_TTL = 2.0
            lock_active = bool(locked_box) and ((now - locked_time) <= LOCK_TTL)

            # --- 5. Draw HUD (Filtered) ---
            boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            primary_box = boxes[0] if boxes else None
            target_to_draw = None
            is_drawing_locked = False

            if lock_active and locked_box:
                best_match = None
                best_match_iou = 0.0
                for b in boxes:
                    iou = _iou((b[0], b[1], b[2], b[3]), locked_box)
                    if iou > 0.3 and iou > best_match_iou:
                        best_match_iou = iou
                        best_match = b
                
                if best_match:
                    target_to_draw = best_match
                    is_drawing_locked = True
                else:
                    target_to_draw = primary_box
            else:
                target_to_draw = primary_box

            if target_to_draw:
                x1, y1, x2, y2, conf, lbl = target_to_draw
                
                if is_drawing_locked:
                    color = TARGET_GREEN
                    label = "LOCKED"
                else:
                    color = TARGET_RED
                    label = "SEEKING"
                
                draw_target_box(frame_rgb, x1, y1, x2, y2, color, thickness=3, corner=15, crosshair=True)
                
                if is_drawing_locked:
                    draw_dynamic_label(frame_rgb, label, (x1, y1, x2, y2), color)
                elif pending:
                    draw_scanline(frame_rgb, x1, y1, x2, y2, color, speed_px_s=140.0)
                    draw_dynamic_label(frame_rgb, label, (x1, y1, x2, y2), color)

            # Static Text
            if plate:
                put_text_static(frame_rgb, plate, (10, 30), scale=1.0, thickness=2)
                if plate != current_plate:
                    current_plate = plate
                    # When plate changes, update button color but do not flash
                    c = score_btn.cget("bg")
                    score_btn.config(text=plate, activebackground=c)
                    _pull_score_async(plate)

            if not boxes and (now - last_det_time) < 2.0:
                put_text_static(frame_rgb, "No detections", (10, 58), scale=0.7, thickness=2)
            
            if not hasattr(_refresh, "_last"): _refresh._last = now
            dt = now - _refresh._last
            _refresh._last = now
            fps = 1.0 / dt if dt > 0 else 0.0
            put_text_static(frame_rgb, f"{fps:4.1f} FPS", (W - 130, 30), scale=0.6, thickness=2)

            target_w, target_h = current_feed_dim
            if frame_rgb.shape[1] != target_w or frame_rgb.shape[0] != target_h:
                frame_disp = cv2.resize(frame_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            else:
                frame_disp = frame_rgb

            img = Image.fromarray(frame_disp)
            feed_label.imgtk = ImageTk.PhotoImage(img)
            feed_label.configure(image=feed_label.imgtk)

        except Exception as e:
            logger.exception(f"Error in UI refresh loop: {e}")
        
        if not stop_evt.is_set():
            root.after(33, _refresh)

    def _on_close():
        stop_evt.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    _refresh()
    
    try:
        root.mainloop()
    finally:
        stop_evt.set()
        try: picam.stop()
        except: pass
        if video_writer: video_writer.release()

