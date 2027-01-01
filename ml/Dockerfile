FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --default-timeout=120 --retries=10 lightgbm==4.7.0 scikit-learn==1.9.1 pandas==3.0.5 joblib==1.6.0
WORKDIR /app
COPY features.py train.py evaluate.py ./
