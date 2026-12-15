from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

KEY = "k" * 40
H = {"X-API-Key": KEY}

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "ktp1.png"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_rejects_wrong_type(client):
    r = client.post("/ktp/extract", headers=H, files={"file": ("a.txt", b"x", "text/plain")})
    assert r.status_code == 415


def test_rejects_corrupt_image(client):
    r = client.post("/ktp/extract", headers=H, files={"file": ("a.png", b"notimage", "image/png")})
    assert r.status_code == 422


def test_rejects_too_large(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    r = client.post("/ktp/extract", headers=H, files={"file": ("a.png", b"xx", "image/png")})
    assert r.status_code == 413


@pytest.mark.skipif(not SAMPLE.exists(), reason="samples/ktp1.png tidak ada")
def test_extract_sample(client):
    r = client.post("/ktp/extract", headers=H, files={"file": (SAMPLE.name, SAMPLE.read_bytes(), "image/png")})
    assert r.status_code == 200
    f = r.json()["fields"]
    assert f["nik"]["value"] == "3508210901840002"
    assert f["tanggal_lahir"]["value"] == "09-01-1984"
    assert f["jenis_kelamin"]["value"] == "LAKI-LAKI"
    assert f["provinsi"]["value"] == "JAWA TIMUR"


def test_auth_missing_key(client):
    r = client.post("/ktp/extract", files={"file": ("a.png", b"x", "image/png")})
    assert r.status_code == 401


def test_auth_wrong_key(client):
    r = client.post("/ktp/extract", headers={"X-API-Key": "salah"},
                    files={"file": ("a.png", b"x", "image/png")})
    assert r.status_code == 401


def test_auth_rotation_next_key_works(client, monkeypatch):
    from pydantic import SecretStr
    from app.config import settings
    monkeypatch.setattr(settings, "api_key_next", SecretStr("n" * 40))
    r = client.post("/ktp/extract", headers={"X-API-Key": "n" * 40},
                    files={"file": ("a.png", b"notimage", "image/png")})
    assert r.status_code == 422  # lolos auth, gagal di validasi gambar


def test_health_is_open(client):
    assert client.get("/health").status_code == 200


def test_refuses_to_start_without_key(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "api_key", None)
    with pytest.raises(RuntimeError, match="KTP_API_KEY"):
        with TestClient(app):
            pass


def test_refuses_weak_key(monkeypatch):
    from pydantic import SecretStr
    from app.config import settings
    monkeypatch.setattr(settings, "api_key", SecretStr("pendek"))
    with pytest.raises(RuntimeError, match="minimal"):
        with TestClient(app):
            pass
