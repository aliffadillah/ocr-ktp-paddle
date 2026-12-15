from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KTP_", env_file=ROOT / ".env")

    # float16 = separuh ukuran, akurasi praktis sama. Ganti ke float32 bila perlu.
    detector_path: Path = ROOT / "model" / "best_float16.tflite"
    detector_threads: int = 4
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45

    ocr_det_model: str = "PP-OCRv5_mobile_det"
    ocr_rec_model: str = "latin_PP-OCRv5_mobile_rec"

    # Wajib. Buat dengan: openssl rand -hex 32. KTP_API_KEY_NEXT dipakai saat rotasi key.
    api_key: SecretStr | None = None
    api_key_next: SecretStr | None = None

    max_upload_mb: int = 8
    crop_pad_ratio: float = 0.15
    # Di bawah ini field ditandai needs_review
    review_confidence: float = 0.80


settings = Settings()
