import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from .config import settings

MIN_KEY_LEN = 32
_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def active_keys() -> list[str]:
    keys = [settings.api_key, settings.api_key_next]
    return [k.get_secret_value() for k in keys if k and k.get_secret_value()]


def validate_config() -> None:
    keys = active_keys()
    if not keys:
        raise RuntimeError("KTP_API_KEY belum diset. Buat dengan: openssl rand -hex 32")
    if any(len(k) < MIN_KEY_LEN for k in keys):
        raise RuntimeError(f"API key minimal {MIN_KEY_LEN} karakter. Buat dengan: openssl rand -hex 32")


def require_api_key(provided: str | None = Security(_header)) -> None:
    ok = False
    for k in active_keys():  # periksa semua key, tanpa berhenti dini
        ok |= secrets.compare_digest((provided or "").encode(), k.encode())
    if not provided or not ok:
        raise HTTPException(401, "API key tidak valid", headers={"WWW-Authenticate": "ApiKey"})
