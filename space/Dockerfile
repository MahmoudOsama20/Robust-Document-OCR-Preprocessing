FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "gradio==6.33.0"
COPY . .

ENV HOST=0.0.0.0 \
    PORT=10000 \
    DOCPREP_LOW_MEMORY=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1
EXPOSE 10000
CMD ["python", "app.py"]
