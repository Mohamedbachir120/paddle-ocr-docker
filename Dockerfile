FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install paddlepaddle first
RUN pip install --no-cache-dir "paddlepaddle==2.6.2"

# Pin NumPy < 2.0 to avoid np.sctypes removal
RUN pip install --no-cache-dir "numpy<2.0"

# Install paddleocr
RUN pip install --no-cache-dir "paddleocr>=2.7,<2.9"

# Install web framework
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    pillow \
    opencv-python-headless \
    python-multipart

# Force numpy stays at 1.x (some packages may have upgraded it)
RUN pip install --no-cache-dir "numpy<2.0"

COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]