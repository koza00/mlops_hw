FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/artifacts/model.pkl

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline.py api.py ./

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
