from datetime import date

import pytest

from app.parsers import (
    nik_birth, parse_gol_darah, parse_nik, parse_provinsi, parse_rt_rw,
    parse_tanggal, parse_tempat_lahir, PARSERS,
)
from app.pipeline import KTPPipeline


def test_nik_valid():
    p = parse_nik("3508210901840002")
    assert p.valid and p.value == "3508210901840002"


@pytest.mark.parametrize("raw", ["35O82I09Ol840002", "3508 2109 0184 0002", "NIK: 3508210901840002"])
def test_nik_ocr_confusions(raw):
    assert parse_nik(raw).value == "3508210901840002"


def test_nik_wrong_length():
    p = parse_nik("35082109018400")
    assert not p.valid and "16" in p.note


def test_nik_invalid_month():
    assert not parse_nik("3508219901840002").valid


def test_nik_birth_male_and_female():
    assert nik_birth("3508210901840002") == (date(1984, 1, 9), "LAKI-LAKI")
    assert nik_birth("3508214901840002") == (date(1984, 1, 9), "PEREMPUAN")


def test_tanggal():
    assert parse_tanggal("1.09-01-1984").value == "09-01-1984"
    assert parse_tanggal("09/01/1984").value == "09-01-1984"
    assert not parse_tanggal("31-02-1984").valid
    assert not parse_tanggal("abc").valid


def test_tempat_lahir_strips_date():
    assert parse_tempat_lahir("KEDIRI, 09-01-1984").value == "KEDIRI"
    assert parse_tempat_lahir("Kediri").value == "KEDIRI"


def test_gol_darah():
    assert parse_gol_darah("").value == "-"
    assert parse_gol_darah("-").value == "-"
    assert parse_gol_darah("AB").value == "AB"



def test_rt_rw():
    assert parse_rt_rw("7008").value == "008"
    assert parse_rt_rw("56").value == "056"
    assert not parse_rt_rw("").valid


@pytest.mark.parametrize("raw,exp", [
    ("SI JAWA TIMUR", "JAWA TIMUR"),
    ("PROVINSI PAPUA BARAT", "PAPUA BARAT"),
    ("PAPUA", "PAPUA"),
    ("PROVINSI DKI JAKARTA", "DKI JAKARTA"),
])
def test_provinsi(raw, exp):
    assert parse_provinsi(raw).value == exp


def test_choice_fields():
    assert PARSERS["jenis_kelamin"]("LAKELAKI").value == "LAKI-LAKI"
    assert PARSERS["agama"]("ISLAN").value == "ISLAM"
    assert PARSERS["status_perkawinan"]("BELUM KAWIN").value == "BELUM KAWIN"
    assert PARSERS["status_perkawinan"]("KAWIN").value == "KAWIN"
    assert PARSERS["kewarganegaraan"]("WNI").value == "WNI"
    assert not PARSERS["agama"]("ZZZZZZ").valid


def _fields(**over):
    base = {k: dict(value=None, valid=True, needs_review=False, note=None) for k in
            ("nik", "tanggal_lahir", "jenis_kelamin")}
    for k, v in over.items():
        base[k].update(v)
    return base


def test_cross_validate_consistent():
    f = _fields(nik=dict(value="3508210901840002"), tanggal_lahir=dict(value="09-01-1984"),
                jenis_kelamin=dict(value="LAKI-LAKI"))
    assert KTPPipeline._cross_validate(f) == []


def test_cross_validate_mismatch_and_fill():
    f = _fields(nik=dict(value="3508210901840002"),
                tanggal_lahir=dict(value=None, valid=False),
                jenis_kelamin=dict(value="PEREMPUAN"))
    w = KTPPipeline._cross_validate(f)
    assert f["tanggal_lahir"]["value"] == "09-01-1984" and f["tanggal_lahir"]["needs_review"]
    assert len(w) == 1 and "jenis_kelamin" in w[0]
