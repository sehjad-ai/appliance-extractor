FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root uid 1000
RUN useradd -m -u 1000 user
WORKDIR /srv
RUN chown -R user:user /srv

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    KMP_BLOCKTIME=0 \
    OMP_WAIT_POLICY=PASSIVE \
    EXTRACTOR_API_KEY=""

# Pre-download PaddleOCR models into /home/user/.paddleocr at build time
RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=False, lang='en', show_log=False)"

COPY --chown=user:user app ./app
COPY --chown=user:user scripts ./scripts
COPY --chown=user:user models ./models
COPY --chown=user:user yolov8n.pt* ./

RUN mkdir -p /srv/dataset/raw_images /srv/runs

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
