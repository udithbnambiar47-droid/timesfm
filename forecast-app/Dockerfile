FROM python:3.12-slim
WORKDIR /app
ENV HF_HOME=/app/hf PYTHONUNBUFFERED=1
# CPU build of torch keeps the image much smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the weights into the image so startup needs no download
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('google/timesfm-2.5-200m-pytorch')"
COPY app.py .
COPY static static
RUN useradd -m web && chown -R web /app
USER web
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
