FROM python:3.13-slim
WORKDIR /app
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt
COPY api.py cli.py data_preparation.py selector.py ./
COPY results/selector.json results/
USER 10001:10001
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
