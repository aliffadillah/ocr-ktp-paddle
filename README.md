# KTP OCR

YOLO (TFLite) mendeteksi 17 field KTP -> PaddleOCR PP-OCRv5 membaca tiap crop -> regex/whitelist
memvalidasi -> JSON dengan confidence per field.

## Jalankan
```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt pytest httpx
# key ada di file .env (KTP_API_KEY); ganti dengan: openssl rand -hex 32
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000
curl -H "X-API-Key: $(grep ^KTP_API_KEY= .env | cut -d= -f2)" -F "file=@samples/ktp1.png;type=image/png" localhost:8000/ktp/extract
```
Server menolak start bila `KTP_API_KEY` kosong atau kurang dari 32 karakter. `/health` tetap terbuka.

## Autentikasi
Header `X-API-Key` wajib di `/ktp/extract` (salah/kosong = 401). Key hanya boleh ada di backend
Anda, jangan di aplikasi mobile/web. Rotasi tanpa downtime: set `KTP_API_KEY_NEXT` = key baru,
update backend ke key baru, lalu tukar `KTP_API_KEY` = key baru dan kosongkan `KTP_API_KEY_NEXT`.
Docs interaktif: `/docs`. Konfigurasi lewat env `KTP_*` (lihat `app/config.py`).

## Tes dan evaluasi
```
PYTHONPATH=. .venv/bin/python -m pytest -q tests
PYTHONPATH=. .venv/bin/python scripts/evaluate.py samples   # samples/<n>.jpg + <n>.json (jawaban benar)
```

## Docker (belum dites build)
```
docker build -t ktp-ocr .
docker run -d --name ktp-ocr -p 8000:8000 --restart unless-stopped \
  --env-file .env ktp-ocr   # .env tidak ikut masuk image
```
Image hanya memuat `best_float16.tflite`. Skala dengan menambah replika container.

## Respons
Tiap field: `value`, `confidence`, `valid`, `needs_review`, `note`, `raw`.
`needs_review=true` bila tidak valid, confidence < `KTP_REVIEW_CONFIDENCE` (0.80), atau bertentangan
dengan NIK. Data KTP adalah data pribadi: jangan simpan gambar atau log nilai field.

## Lisensi
Model YOLO dilatih dengan Ultralytics (AGPL-3.0). Runtime tidak memakai paket `ultralytics`,
tetapi periksa ketentuan lisensi untuk pemakaian komersial.
# ocr-ktp-paddle
# ocr-ktp-paddle
# ocr-ktp-paddle
# ocr-ktp-paddle
