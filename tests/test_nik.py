from app import nik
from app.parsers import parse_nik

TRUE = "3508210901840002"


def test_structure():
    assert nik.structure_ok(TRUE)
    assert not nik.structure_ok("8508210901840002")  # provinsi 85 tidak ada
    assert not nik.structure_ok("3508213201840002")  # bulan 32? hari 32 -> mustahil
    assert not nik.structure_ok(TRUE[:15])


def test_province_error_reported():
    p = parse_nik("8508210901840002")
    assert not p.valid and "provinsi" in p.note


def test_vote_fixes_single_variant_error():
    # varian ke-2 salah baca satu digit; dua varian lain benar -> menang mayoritas
    cands = [(TRUE, .9), (TRUE[:5] + "7" + TRUE[6:], .9), (TRUE, .8)]
    assert nik.vote(cands)[0] == TRUE


def test_pick_best_prefers_structurally_valid():
    bad = TRUE[:8] + "99" + TRUE[10:]  # 16 digit, bulan 99 mustahil
    assert nik.pick_best([(bad, .99), (TRUE, .7)])[0] == TRUE


def test_pick_best_without_16_digits_takes_closest():
    assert nik.pick_best([(TRUE[:14], .9), (TRUE[:15], .5)])[0] == TRUE[:15]


def test_repair_extra_digit():
    assert nik.repair(TRUE[:8] + "7" + TRUE[8:], "09-01-1984")[0] == TRUE


def test_repair_missing_digit_in_date_region():
    # digit '4' hilang di bagian tahun; unik karena tanggal lahir mengunci digit 7-12
    broken = TRUE[:11] + TRUE[12:]
    assert nik.repair(broken, "09-01-1984")[0] == TRUE


def test_repair_missing_digit_at_tail_is_ambiguous():
    # digit terakhir hilang -> 10 kemungkinan, tidak boleh menebak
    assert nik.repair(TRUE[:15], "09-01-1984") is None


def test_repair_wrong_date_digits_uses_gender():
    broken = TRUE[:6] + "99" + TRUE[8:]
    assert nik.repair(broken, "09-01-1984", female=False)[0] == TRUE
    assert nik.repair(broken, "09-01-1984", female=True)[0] == "3508214901840002"


def test_repair_leaves_valid_nik_alone():
    assert nik.repair(TRUE, "10-02-1990") is None


