# Multi-stage production container for Satellite Image Change Detection System
FROM python:3.12-slim

# Install system libraries for OpenCV, GDAL, and Rasterio
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency specifications first to leverage Docker layer caching
COPY requirements.txt .

# Install CPU PyTorch and Python packages
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy application source code, models, and templates
COPY . .

# Ensure storage directories exist with appropriate permissions
RUN mkdir -p uploads static_uploads dataset/matplotlib_cache && \
    chmod -R 777 uploads static_uploads dataset/matplotlib_cache

# Set production environment variables
ENV PYTHONUNBUFFERED=1 \
    FLASK_ENV=production \
    MPLCONFIGDIR=/app/dataset/matplotlib_cache \
    PORT=5000

EXPOSE 5000

# Health check to ensure service vitality
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:5000/ || exit 1

# Launch application via Gunicorn WSGI server with 4 worker threads
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--threads", "4", "--timeout", "120", "app:app"]
