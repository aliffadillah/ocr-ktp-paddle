"""Pembacaan NIK yang diperkuat: validasi struktur, voting antar varian, perbaikan panjang."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import cv2
import numpy as np

# Kode provinsi (2 digit pertama NIK) yang dipakai Dukcapil.
PROVINCE_CODES = {
    "11", "12", "13", "14", "15", "16", "17", "18", "19", "21",
    "31", "32", "33", "34", "35", "36", "51", "52", "53",
    "61", "62", "63", "64", "65", "71", "72", "73", "74", "75", "76",
    "81", "82", "91", "92", "93", "94", "95", "96",
}


def birth_part(nik: str) -> tuple[int, int, int, bool] | None:
    """(hari, bulan, yy, perempuan) dari digit 7-12, atau None bila tanggal mustahil."""
    day, month, yy = int(nik[6:8]), int(nik[8:10]), int(nik[10:12])
    female = day > 40
    day = day - 40 if female else day
    year = 2000 + yy if yy <= date.today().year % 100 else 1900 + yy
    try:
        date(year, month, day)
    except ValueError:
        return None
    return day, month, yy, female


def structure_ok(nik: str) -> bool:
    return (
        len(nik) == 16 and nik.isdigit()
        and nik[:2] in PROVINCE_CODES
        and nik[2:6] != "0000"
        and birth_part(nik) is not None
    )


def vote(cands: list[tuple[str, float]]) -> tuple[str, float] | None:
    """Voting per posisi di antara kandidat 16 digit, dibobot confidence."""
    c16 = [(d, w) for d, w in cands if len(d) == 16]
    if not c16:
        return None
    out, conf = [], []
    for i in range(16):
        tally: dict[str, float] = defaultdict(float)
        for d, w in c16:
            tally[d[i]] += w
        digit = max(tally, key=tally.get)
        out.append(digit)
        conf.append(tally[digit] / sum(tally.values()))
    # confidence akhir: rata-rata confidence OCR terbaik x kesepakatan terendah antar varian
    best_w = max(w for _, w in c16)
    return "".join(out), best_w * min(conf)


def pick_best(cands: list[tuple[str, float]]) -> tuple[str, float]:
    """Pilih hasil akhir: voting 16 digit bila ada, kalau tidak yang panjangnya paling dekat 16."""
    cands = [(d, w) for d, w in cands if d]
    if not cands:
        return "", 0.0
    v = vote(cands)
    if v:
        # Bila ada kandidat 16 digit yang struktur-valid dan hasil voting tidak, utamakan yang valid.
        valid = [(d, w) for d, w in cands if structure_ok(d)]
        if valid and not structure_ok(v[0]):
            return max(valid, key=lambda x: x[1])
        return v
    return min(cands, key=lambda x: (abs(len(x[0]) - 16), -x[1]))


def birth_targets(ddmmyyyy: str) -> set[str]:
    """Kemungkinan digit 7-12 NIK dari 'DD-MM-YYYY' (laki-laki dan perempuan)."""
    d, m, y = ddmmyyyy.split("-")
    return {f"{int(d):02d}{m}{y[2:]}", f"{int(d) + 40:02d}{m}{y[2:]}"}


def repair(digits: str, ddmmyyyy: str | None, female: bool | None = None) -> tuple[str, str] | None:
    """Coba perbaiki NIK yang tidak valid memakai tanggal lahir. Return (nik, catatan) atau None."""
    if not ddmmyyyy or not digits:
        return None
    targets = birth_targets(ddmmyyyy)
    if female is not None:  # jenis kelamin dari field lain mengunci hari (+40 = perempuan)
        targets = {t for t in targets if (int(t[:2]) > 40) == female}

    def ok(c: str) -> bool:
        return structure_ok(c) and c[6:12] in targets

    # Panjang 16 tapi bagian tanggal salah baca: timpa digit 7-12 dari tanggal lahir.
    if len(digits) == 16:
        if structure_ok(digits):
            return None  # sudah valid; beda tanggal ditangani sebagai peringatan
        found = {digits[:6] + t + digits[12:] for t in targets}
        found = {c for c in found if structure_ok(c)}
        # pilih yang jenis kelaminnya paling dekat dengan hasil baca (digit hari pertama)
        if found:
            best = min(found, key=lambda c: abs(int(c[6]) - int(digits[6])))
            return best, "digit 7-12 dikoreksi dari tanggal lahir"
        return None

    # Kelebihan 1 digit: hapus satu digit, terima hanya bila hasilnya unik dan konsisten.
    if len(digits) == 17:
        found = {digits[:i] + digits[i + 1:] for i in range(17)}
        found = {c for c in found if ok(c)}
        if len(found) == 1:
            return found.pop(), "kelebihan 1 digit, dikoreksi dengan tanggal lahir"
        return None

    # Kurang 1 digit: sisipkan satu digit, terima hanya bila unik.
    if len(digits) == 15:
        found = {
            digits[:i] + str(n) + digits[i:] for i in range(16) for n in range(10)
        }
        found = {c for c in found if ok(c)}
        if len(found) == 1:
            return found.pop(), "kurang 1 digit, disisipkan dengan tanggal lahir"
    return None


def variants(crop: np.ndarray):
    """Varian gambar crop NIK. Yang pertama (asli) dicoba dulu; sisanya hanya bila perlu."""
    yield "asli", crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = 2 if crop.shape[0] < 120 else 1
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)
    yield "clahe", cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
    blur = cv2.GaussianBlur(clahe, (0, 0), 1.2)
    sharp = cv2.addWeighted(clahe, 1.8, blur, -0.8, 0)
    yield "sharpen", cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
    binar = cv2.adaptiveThreshold(
        clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
    )
    yield "binarisasi", cv2.cvtColor(binar, cv2.COLOR_GRAY2BGR)
