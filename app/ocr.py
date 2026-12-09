"""PaddleOCR PP-OCRv5 untuk crop satu field."""
from __future__ import annotations

import os
import threading

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from paddleocr import PaddleOCR


class FieldOCR:
    def __init__(self, det_model: str, rec_model: str):
        self._ocr = PaddleOCR(
            text_detection_model_name=det_model,
            text_recognition_model_name=rec_model,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_rec_score_thresh=0.0,
        )
        self._lock = threading.Lock()

    def read(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """Return (teks, confidence rata-rata). Baris diurut atas ke bawah."""
        # Crop kecil: perbesar supaya detektor teks tidak melewatkannya.
        h = crop_bgr.shape[0]
        if h < 64:
            s = 64 / h
            crop_bgr = cv2.resize(crop_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        with self._lock:
            res = self._ocr.predict(crop_bgr)
        if not res:
            return "", 0.0
        r = res[0]
        texts, scores, polys = r["rec_texts"], r["rec_scores"], r["rec_polys"]
        if not texts:
            return "", 0.0
        order = sorted(range(len(texts)), key=lambda i: float(np.min(polys[i][:, 1])))
        text = " ".join(texts[i].strip() for i in order)
        conf = float(np.mean([scores[i] for i in order]))
        return text, conf
