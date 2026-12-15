FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    HOME=/home/app

# libgomp1: runtime Paddle/TFLite. libglib2.0-0: OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

# Non-root. Model PaddleOCR diunduh saat build (-> ~/.paddlex) agar start tanpa internet.
USER app
RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(text_detection_model_name='PP-OCRv5_mobile_det', text_recognition_model_name='latin_PP-OCRv5_mobile_rec', use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)"

COPY --chown=app:app app ./app
COPY --chown=app:app server.py .
COPY --chown=app:app model/best_float16.tflite ./model/best_float16.tflite

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"

# 1 worker: tiap worker memuat model sendiri. Skala dengan menambah replika container.
# KTP_API_KEY wajib diberikan saat run (--env-file .env), tidak disimpan di image.
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
