FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 ANONYMIZED_TELEMETRY=False HF_HUB_DISABLE_XET=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu && \
    pip install --no-cache-dir -r requirements.txt && \
    useradd -m rag && mkdir /srv/data /home/rag/.cache && chown -R rag:rag /srv/data /home/rag
COPY app app
COPY evals/models.py evals/models.py
USER rag
CMD ["uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"]
