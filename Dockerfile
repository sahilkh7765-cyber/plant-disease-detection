# CPU-only image for the Gradio demo (no CUDA needed for inference)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PORT=7860

WORKDIR /app

# CPU wheels of torch are ~200 MB instead of ~2.5 GB for the CUDA build
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY models/ models/
COPY examples/ examples/
COPY app.py .

# run as a non-root user
RUN useradd -m appuser
USER appuser

EXPOSE 7860
CMD ["python", "app.py"]
