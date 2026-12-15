from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .auth import require_api_key, validate_config
from .config import settings
from .pipeline import InvalidImage, KTPPipeline

ALLOWED = {"image/jpeg", "image/png", "image/webp"}
state: dict[str, KTPPipeline] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    validate_config()  # gagal cepat bila API key tidak ada/lemah
    state["pipe"] = KTPPipeline()  # model dimuat sekali saat start
    yield
    state.clear()


app = FastAPI(title="KTP OCR", lifespan=lifespan)


class Field(BaseModel):
    value: str | None
    confidence: float
    valid: bool
    needs_review: bool
    note: str | None = None
    raw: str | None = None


class ExtractResponse(BaseModel):
    fields: dict[str, Field]
    warnings: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


# `def` (bukan async): FastAPI menjalankannya di threadpool, event loop tidak terblokir.
@app.post("/ktp/extract", response_model=ExtractResponse, dependencies=[Depends(require_api_key)])
def extract(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "gunakan JPEG/PNG/WEBP")
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"maksimal {settings.max_upload_mb} MB")
    try:
        return state["pipe"].extract(data)
    except InvalidImage as e:
        raise HTTPException(422, str(e))
