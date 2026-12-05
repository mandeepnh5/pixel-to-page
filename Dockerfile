FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch first, so the project install below does not pull the CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .

# Chromium and its system libraries, then CLIP, so the first request is not slow.
# Playwright's bundled Node.js needs libatomic1, which the slim image lacks.
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 && rm -rf /var/lib/apt/lists/* \
 && playwright install --with-deps chromium \
 && python -c "from transformers import CLIPModel, CLIPProcessor; CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')"

COPY data ./data
COPY ui ./ui
COPY docs ./docs
COPY results ./results

ENV PORT=7860 \
    API_BASE_URL=http://host.docker.internal:11434/v1
EXPOSE 7860

CMD ["sh", "-c", "uvicorn pixeltopage.server.app:app --host 0.0.0.0 --port ${PORT}"]
