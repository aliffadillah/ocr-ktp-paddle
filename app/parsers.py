"""Normalisasi + validasi per field. Murni fungsi, mudah dites."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from rapidfuzz import fuzz, process

AGAMA = ["ISLAM", "KRISTEN", "KATOLIK", "HINDU", "BUDHA", "KONGHUCU"]
STATUS = ["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"]
JK = ["LAKI-LAKI", "PEREMPUAN"]
WN = ["WNI", "WNA"]
GOL_DARAH = ["A", "B", "AB", "O"]
PROVINSI = [
    "ACEH", "SUMATERA UTARA", "SUMATERA BARAT", "RIAU", "JAMBI", "SUMATERA SELATAN",
    "BENGKULU", "LAMPUNG", "KEPULAUAN BANGKA BELITUNG", "KEPULAUAN RIAU",
    "DKI JAKARTA", "JAWA BARAT", "JAWA TENGAH", "DAERAH ISTIMEWA YOGYAKARTA",
    "JAWA TIMUR", "BANTEN", "BALI", "NUSA TENGGARA BARAT", "NUSA TENGGARA TIMUR",
    "KALIMANTAN BARAT", "KALIMANTAN TENGAH", "KALIMANTAN SELATAN", "KALIMANTAN TIMUR",
    "KALIMANTAN UTARA", "SULAWESI UTARA", "SULAWESI TENGAH", "SULAWESI SELATAN",
    "SULAWESI TENGGARA", "GORONTALO", "SULAWESI BARAT", "MALUKU", "MALUKU UTARA",
    "PAPUA", "PAPUA BARAT", "PAPUA BARAT DAYA", "PAPUA SELATAN", "PAPUA TENGAH",
    "PAPUA PEGUNUNGAN",
]

# Salah baca OCR -> digit
_TO_DIGIT = str.maketrans({
    "O": "0", "o": "0", "D": "0", "Q": "0",
    "I": "1", "l": "1", "i": "1", "L": "1", "|": "1", "!": "1",
    "Z": "2", "z": "2", "E": "3",
    "A": "4", "S": "5", "s": "5", "G": "6", "b": "6",
    "T": "7", "B": "8", "g": "9", "q": "9",
})


@dataclass
class Parsed:
    value: str | None
    valid: bool = True
    note: str | None = None


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s.translate(_TO_DIGIT))


def _upper(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 .,'/\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip().upper()


def _choice(s: str, options: list[str], cutoff: int = 70) -> Parsed:
    s = _upper(s)
    if not s:
        return Parsed(None, False, "kosong")
    m = process.extractOne(s, options, scorer=fuzz.ratio, score_cutoff=cutoff)
    if m:
        return Parsed(m[0], True, None if m[0] == s else f"dikoreksi dari '{s}'")
    return Parsed(s, False, "tidak ada di daftar")


def nik_digits(s: str) -> str:
    """Ambil digit NIK dari teks OCR. Digit asli didahulukan; huruf mirip angka dikoreksi
    hanya bila digit asli belum 16 (supaya label seperti 'NIK' tidak jadi angka)."""
    d = re.sub(r"\D", "", s)
    if len(d) != 16:
        d = _digits(re.sub(r"^\s*N\s*I\s*K\s*[:.]?", "", s, flags=re.I))
    return d


def parse_nik(s: str) -> Parsed:
    from .nik import PROVINCE_CODES, structure_ok
    d = nik_digits(s)
    if len(d) != 16:
        return Parsed(d or None, False, f"panjang {len(d)}, harus 16")
    if structure_ok(d):
        return Parsed(d)
    if d[:2] not in PROVINCE_CODES:
        return Parsed(d, False, f"kode provinsi '{d[:2]}' tidak dikenal")
    return Parsed(d, False, "tanggal pada NIK tidak valid")


def nik_birth(nik: str | None) -> tuple[date | None, str | None]:
    """Tanggal lahir dan jenis kelamin dari NIK (tahun 2 digit -> abad terdekat)."""
    if not nik or len(nik) != 16:
        return None, None
    day, month, yy = int(nik[6:8]), int(nik[8:10]), int(nik[10:12])
    gender = "PEREMPUAN" if day > 40 else "LAKI-LAKI"
    day = day - 40 if day > 40 else day
    year = 2000 + yy if yy <= date.today().year % 100 else 1900 + yy
    try:
        return date(year, month, day), gender
    except ValueError:
        return None, gender


def parse_tanggal(s: str) -> Parsed:
    m = re.search(r"(\d{2})\D?(\d{2})\D?(\d{4})", s.translate(_TO_DIGIT))
    if not m:
        return Parsed(None, False, "format tanggal tidak ditemukan")
    d, mo, y = (int(g) for g in m.groups())
    try:
        date(y, mo, d)
    except ValueError:
        return Parsed(f"{d:02d}-{mo:02d}-{y}", False, "tanggal tidak valid")
    return Parsed(f"{d:02d}-{mo:02d}-{y}")


def parse_tempat_lahir(s: str) -> Parsed:
    """Crop kadang memuat 'KEDIRI, 09-01-1984' sekaligus."""
    s = re.split(r"[\d]{2}[-/ ]?[\d]{2}", _upper(s), maxsplit=1)[0]
    s = re.sub(r"[^A-Z .'\-]", "", s).strip(" ,.-")
    return Parsed(s or None, bool(s), None if s else "kosong")


def parse_gol_darah(s: str) -> Parsed:
    s = re.sub(r"[^A-Za-z]", "", s).upper()
    if not s or s in {"-", ""}:
        return Parsed("-", True, "tidak diisi")
    return _choice(s, GOL_DARAH, cutoff=50)


def parse_rt_rw(s: str) -> Parsed:
    d = _digits(s)
    if not d:
        return Parsed(None, False, "kosong")
    return Parsed(d[-3:].zfill(3))


def parse_text(s: str) -> Parsed:
    v = _upper(s)
    return Parsed(v or None, bool(v), None if v else "kosong")


def parse_provinsi(s: str) -> Parsed:
    v = re.sub(r"^(PROVINSI|PROPINSI)\s*", "", _upper(s))
    if v in PROVINSI:
        return Parsed(v)
    # token_set_ratio tahan awalan terpotong ("SI JAWA TIMUR") tetapi memberi 100 pada semua
    # subset ("PAPUA" vs "PAPUA BARAT"); jadi saring dengannya, urutkan dengan ratio biasa.
    cands = [h[0] for h in process.extract(v, PROVINSI, scorer=fuzz.token_set_ratio,
                                          score_cutoff=80, limit=None)]
    if cands:
        name = max(cands, key=lambda c: fuzz.ratio(v, c))
        return Parsed(name, True, f"dikoreksi dari '{v}'")
    return Parsed(v or None, False, "tidak ada di daftar" if v else "kosong")


def parse_kabupaten(s: str) -> Parsed:
    v = _upper(s)
    return Parsed(v or None, bool(v), None if v else "kosong")


PARSERS = {
    "nik": parse_nik,
    "nama": parse_text,
    "tempat_lahir": parse_tempat_lahir,
    "tanggal_lahir": parse_tanggal,
    "jenis_kelamin": lambda s: _choice(s, JK),
    "gol_darah": parse_gol_darah,
    "alamat": parse_text,
    "rt": parse_rt_rw,
    "rw": parse_rt_rw,
    "kelurahan": parse_text,
    "kecamatan": parse_text,
    "kabupaten": parse_kabupaten,
    "provinsi": parse_provinsi,
    "agama": lambda s: _choice(s, AGAMA),
    "status_perkawinan": lambda s: _choice(s, STATUS),
    "kewarganegaraan": lambda s: _choice(s, WN, cutoff=60),
    "pekerjaan": parse_text,
}
