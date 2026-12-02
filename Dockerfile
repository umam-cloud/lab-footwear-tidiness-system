FROM python:3.11-slim

# Mencegah Python membuat file .pyc dan memastikan log langsung tampil
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8090

WORKDIR /app

# Dependensi sistem untuk OpenCV (libgl1, libglib2.0-0) dan XGBoost (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependensi Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin seluruh kode aplikasi, model, template, dan dataset sampel
COPY . .

EXPOSE 8090

CMD ["python", "app.py"]
