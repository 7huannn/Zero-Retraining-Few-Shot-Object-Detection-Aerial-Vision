FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir -r requirements.txt

# Weights are baked in so the container also runs without a network.
ENV HF_HOME=/app/.cache/huggingface YOLO_CONFIG_DIR=/app/.cache
COPY scripts/download_weights.py scripts/
RUN python scripts/download_weights.py \
 && python -c "import open_clip; open_clip.create_model('MobileCLIP2-S0', pretrained='dfndr2b')"

# Listed one by one, so stray local files (.env, notes, keys) cannot end up in the image.
COPY predict.py stream.py evaluate.py ./
COPY src/ src/
COPY scripts/ scripts/
ENTRYPOINT ["python"]
CMD ["stream.py", "--help"]
