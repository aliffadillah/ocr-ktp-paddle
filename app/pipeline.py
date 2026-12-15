"""Orkestrasi: decode -> deteksi field -> OCR -> parse -> validasi silang."""
from __future__ import annotations

import cv2
import numpy as np

from .config import settings
from .detector import CLASS_NAMES, FieldDetector
from .ocr import FieldOCR
from . import nik as nikmod
from .parsers import PARSERS, nik_birth, nik_digits, parse_nik

MAX_SIDE = 2000
ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]


class InvalidImage(ValueError):
    pass


class KTPPipeline:
    def __init__(self):
        self.detector = FieldDetector(
            settings.detector_path, settings.detector_threads,
            settings.conf_threshold, settings.iou_threshold,
        )
        self.ocr = FieldOCR(settings.ocr_det_model, settings.ocr_rec_model)

    @staticmethod
    def decode(data: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # patuhi EXIF
        if img is None:
            raise InvalidImage("file bukan gambar yang valid")
        s = MAX_SIDE / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return img

    def _detect_best_rotation(self, img: np.ndarray):
        """Foto HP kadang miring 90/180. Pilih rotasi dengan deteksi terbanyak."""
        best = (None, img, self.detector.detect(img))
        if len(best[2]) >= 10:
            return best
        for rot in ROTATIONS[1:]:
            r = cv2.rotate(img, rot)
            d = self.detector.detect(r)
            if len(d) > len(best[2]):
                best = (rot, r, d)
        return best

    def _crop(self, img: np.ndarray, box) -> np.ndarray:
        x1, y1, x2, y2 = box
        px = int((x2 - x1) * settings.crop_pad_ratio)
        py = int((y2 - y1) * settings.crop_pad_ratio)
        h, w = img.shape[:2]
        return img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]

    def _read_nik(self, img: np.ndarray, box) -> tuple[str, float]:
        """Baca NIK dari beberapa varian gambar, berhenti lebih awal bila sudah yakin."""
        x1, y1, x2, y2 = box
        # NIK sering terpotong di tepi: beri bantalan horizontal lebih lebar.
        w, h = x2 - x1, y2 - y1
        H, W = img.shape[:2]
        crop = img[max(0, y1 - int(h * .25)):min(H, y2 + int(h * .25)),
                   max(0, x1 - int(w * .08)):min(W, x2 + int(w * .08))]
        cands: list[tuple[str, float]] = []
        for _, v in nikmod.variants(crop):
            raw, conf = self.ocr.read(v)
            digits = nik_digits(raw)
            if digits:
                cands.append((digits, conf))
            if len(cands) == 1 and nikmod.structure_ok(digits) and conf >= 0.95:
                break  # varian asli sudah meyakinkan
            best = nikmod.pick_best(cands)
            agree = [c for c in cands if c[0] == best[0]]
            if len(agree) >= 2 and nikmod.structure_ok(best[0]):
                break  # dua varian sepakat
        digits, conf = nikmod.pick_best(cands)
        return digits, conf

    def extract(self, data: bytes) -> dict:
        img = self.decode(data)
        _, img, dets = self._detect_best_rotation(img)

        fields: dict[str, dict] = {}
        for name in CLASS_NAMES:
            d = dets.get(name)
            if d is None:
                fields[name] = dict(value=None, confidence=0.0, valid=False,
                                    needs_review=True, note="field tidak terdeteksi", raw=None)
                continue
            if name == "nik":
                raw, ocr_conf = self._read_nik(img, d.box)
                p = parse_nik(raw)
            else:
                raw, ocr_conf = self.ocr.read(self._crop(img, d.box))
                p = PARSERS[name](raw)
            conf = round(min(d.conf, ocr_conf) if raw else 0.0, 4)
            fields[name] = dict(
                value=p.value, confidence=conf, valid=p.valid,
                needs_review=(not p.valid) or conf < settings.review_confidence,
                note=p.note, raw=raw,
            )

        warnings = self._cross_validate(fields)
        return {"fields": fields, "warnings": warnings}

    @staticmethod
    def _cross_validate(f: dict) -> list[str]:
        w: list[str] = []
        # Perbaiki NIK yang tidak valid memakai tanggal lahir sebagai jangkar.
        n = f["nik"]
        if not n["valid"] and n["value"]:
            tgl = f["tanggal_lahir"]["value"] if f["tanggal_lahir"]["valid"] else None
            jk = f["jenis_kelamin"]["value"] if f["jenis_kelamin"]["valid"] else None
            female = None if jk is None else jk == "PEREMPUAN"
            fixed = nikmod.repair(n["value"], tgl, female)
            if fixed:
                n.update(value=fixed[0], valid=True, needs_review=True, note=fixed[1])
                w.append(f"nik diperbaiki: {fixed[1]}")
        nik = n["value"] if n["valid"] else None
        born, gender = nik_birth(nik)
        if born:
            tgl = f["tanggal_lahir"]["value"]
            expected = born.strftime("%d-%m-%Y")
            if tgl and tgl != expected:
                w.append(f"tanggal_lahir '{tgl}' beda dengan NIK '{expected}'")
                f["tanggal_lahir"]["needs_review"] = True
            if not f["tanggal_lahir"]["valid"]:
                f["tanggal_lahir"].update(value=expected, valid=True, needs_review=True,
                                          note="diisi dari NIK")
            jk = f["jenis_kelamin"]["value"]
            if jk and jk != gender:
                w.append(f"jenis_kelamin '{jk}' beda dengan NIK '{gender}'")
                f["jenis_kelamin"]["needs_review"] = True
        return w
