# Stage 1: Build Web Frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/web
COPY web/package*.json ./
RUN npm install
COPY web/ ./
RUN npm run build

# Stage 2: Python Backend with LaMa Neural Engine
FROM python:3.11-slim
WORKDIR /app

# Install system dependencies for OpenCV and network
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and pre-built frontend
COPY gemini_unmark/ ./gemini_unmark/
COPY pyproject.toml server.py lama_unmark.py ./
RUN pip install --no-cache-dir -e .
COPY --from=frontend-builder /app/web/dist ./web/dist

# Pre-download LaMa model so startup is instant
RUN python -c "from gemini_unmark.lama import LamaInpainter; inpainter = LamaInpainter(); print('Model ready')"

# Expose standard port (7860 for Hugging Face Spaces, or 8000)
ENV PORT=7860
EXPOSE 7860

CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "7860"]
