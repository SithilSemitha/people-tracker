FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-server.txt ./
# CPU wheels avoid installing the CUDA runtime on ordinary Docker Desktop hosts.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-server.txt
RUN useradd --uid 10001 --create-home tracker
COPY main.py web_app.py face_identity.py office_records.py operator_access.py office_tracker.yaml download_models.py ./
COPY templates ./templates
COPY static ./static
COPY yolo11n.pt ./yolo11n.pt
COPY models ./models
COPY docker_start.py ./docker_start.py
RUN mkdir -p /app/data && chown -R tracker:tracker /app
USER tracker
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import socket; socket.create_connection(('127.0.0.1',5000),3).close()"
CMD ["python", "docker_start.py"]
