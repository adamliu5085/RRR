"""
File: plate_ocr.py
GPT-powered OCR helper (model 'gpt-4.1-mini').
- Reads API key from ENV OPENAI_API_KEY or ./openai_api_key.txt
- Accepts a NumPy BGR crop or a file path.
- Returns ONLY the inferred plate text ('' on failure).
"""

from __future__ import annotations
import os, base64, cv2, numpy as np
from typing import Union, Optional
from datetime import datetime
from openai import OpenAI

def _get_key() -> str:
    # Prioritize Env Var
    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key.strip()
    try:
        with open("openai-api-key.txt") as f:
            return f.read().strip()
    except FileNotFoundError:
        print("ERROR: OpenAI API key missing. Set OPENAI_API_KEY env or create 'openai-api-key.txt'")
        return ""

# Initialize client only if key exists
_KEY = _get_key()
_CLIENT = OpenAI(api_key=_KEY) if _KEY else None
_MODEL  = "gpt-4.1-mini"

def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")

def _jpeg_b64(bgr: np.ndarray, max_side: int = 512, quality: int = 80) -> str:
    """
    Encodes a BGR numpy array to a base64 JPEG string.
    Resize if larger than max_side to save tokens/bandwidth.
    """
    h, w = bgr.shape[:2]
    m = max(h, w)
    if m > max_side:
        s = max_side / float(m)
        bgr = cv2.resize(bgr, (max(1,int(w*s)), max(1,int(h*s))), interpolation=cv2.INTER_AREA)
    
    # cv2.imencode expects BGR
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode()

def recognise_plate_text(img: Union[np.ndarray, str]) -> str:
    """
    img : NumPy BGR crop or file path.
    returns the plate text or "" on failure.
    """
    if not _CLIENT:
        return ""

    if isinstance(img, str):
        tmp = cv2.imread(img)
        if tmp is None:
            print(f"[{_now()}] GPT OCR ‼ Failed to load file: {img}")
            return ""
        img = tmp

    # Encode BGR -> JPEG Base64
    b64 = _jpeg_b64(img)
    if not b64:
        print(f"[{_now()}] GPT OCR ‼ JPEG encoding failed")
        return ""

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    "OCR an American license plate. Only OCR the plate characters (no spaces, no extras). "
                    "Replace all O's with 0's. If no plate is recognized respond with nothing"
                )},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}" }},
            ],
        }
    ]

    try:
        resp = _CLIENT.chat.completions.create(model=_MODEL, messages=messages)
        txt = (resp.choices[0].message.content or "").strip()
        return txt
    except Exception as e:
        print(f"[{_now()}] GPT OCR ‼ API error: {e}")
        return ""

