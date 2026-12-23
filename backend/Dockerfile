FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    swig \
    ffmpeg \
    libgl1 \
    libegl1 \
    libegl-mesa0 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
# The container trains on the CPU, so take the much smaller CPU build of PyTorch.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create models directory
RUN mkdir -p models

EXPOSE 8000

ENV WEBSOCKET_HOST=0.0.0.0
ENV WEBSOCKET_PORT=8000
ENV MODEL_SAVE_PATH=/app/models
ENV MUJOCO_GL=egl

HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "main.py"]
