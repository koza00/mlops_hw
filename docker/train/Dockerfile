FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline.py train.py ./

CMD ["python", "train.py", "--artifacts-dir", "/artifacts"]
