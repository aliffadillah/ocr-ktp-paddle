"""Detektor field KTP (YOLO, export TFLite) -> box per field."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

# Urutan sama dengan names di model/metadata.yaml
CLASS_NAMES = [
    "agama", "alamat", "gol_darah", "jenis_kelamin", "kabupaten", "kecamatan",
    "kelurahan", "kewarganegaraan", "nama", "nik", "pekerjaan", "provinsi",
    "rt", "rw", "status_perkawinan", "tanggal_lahir", "tempat_lahir",
]
INPUT_SIZE = 640
PAD_VALUE = 114


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 di koordinat gambar asli


class FieldDetector:
    def __init__(self, model_path, threads: int, conf: float, iou: float):
        self._it = Interpreter(model_path=str(model_path), num_threads=threads)
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]["index"]
        self._out = self._it.get_output_details()[0]["index"]
        self._conf = conf
        self._iou = iou
        # Interpreter TFLite tidak thread-safe.
        self._lock = threading.Lock()

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = INPUT_SIZE / max(h, w)
        nw, nh = round(w * r), round(h * r)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), PAD_VALUE, np.uint8)
        px, py = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
        canvas[py:py + nh, px:px + nw] = resized
        return canvas, r, px, py

    def detect(self, bgr: np.ndarray) -> dict[str, Detection]:
        """Kembalikan satu deteksi terbaik per kelas (KTP: tiap field hanya satu)."""
        canvas, r, px, py = self._letterbox(bgr)
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        with self._lock:
            self._it.set_tensor(self._in, x[None])
            self._it.invoke()
            out = self._it.get_tensor(self._out)[0].T  # (8400, 4 + nc)

        boxes, scores = out[:, :4], out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self._conf
        boxes, cls, conf = boxes[keep], cls[keep], conf[keep]
        if not len(conf):
            return {}

        # Export TFLite Ultralytics: xywh ternormalisasi 0-1; jaga-jaga bila piksel.
        if boxes.max() <= 2.0:
            boxes = boxes * INPUT_SIZE
        cx, cy, bw, bh = boxes.T
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)

        h, w = bgr.shape[:2]
        xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - px) / r).clip(0, w)
        xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - py) / r).clip(0, h)

        xywh = [[int(a), int(b), int(c - a), int(d - b)] for a, b, c, d in xyxy]
        idx = cv2.dnn.NMSBoxesBatched(
            xywh, conf.tolist(), cls.tolist(), self._conf, self._iou
        )
        best: dict[str, Detection] = {}
        for i in np.array(idx).flatten():
            name = CLASS_NAMES[int(cls[i])]
            if name not in best or conf[i] > best[name].conf:
                x1, y1, x2, y2 = (int(v) for v in xyxy[i])
                best[name] = Detection(name, float(conf[i]), (x1, y1, x2, y2))
        return best
