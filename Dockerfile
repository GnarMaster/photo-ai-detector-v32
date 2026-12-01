# Render deploy: team repo code + DDA weights at /app, this repo at /app/experiments
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Team repo (code only). Its tracked .env holds a leaked shared key: delete it, never ship it.
RUN git clone --depth 1 https://github.com/junha100/photo-verification.git /app \
    && rm -rf /app/.git /app/.env /app/UI /app/Admin /app/tools

# The two model files demo/server.py needs, size/sha256 from the team's model-manifest.json
ARG REL=https://github.com/junha100/photo-verification/releases/download/models-v1
RUN mkdir -p .local/dda-head-adaptation \
    && curl -fL --retry 3 -o .local/dda-detector/DDA_ckpt.pth $REL/dda-pretrained.pth \
    && curl -fL --retry 3 -o .local/dda-head-adaptation/candidate-head.pt $REL/dda-adapted-head.pt \
    && echo "b27a31d39374803ddeff02bfabb2be76e190b04300490cddfafb24f683f37e3e  .local/dda-detector/DDA_ckpt.pth" | sha256sum -c - \
    && echo "204c7d97ec6c07e38674c5543a48afda03f757766c5b153f57e78ef50d443721  .local/dda-head-adaptation/candidate-head.pt" | sha256sum -c -

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir numpy pillow

COPY . /app/experiments

ENV HOST=0.0.0.0 PORT=10000 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
EXPOSE 10000
CMD ["python", "-B", "-u", "experiments/demo/server.py"]
