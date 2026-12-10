FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RECEITA_API_URL=http://api:8000

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir streamlit requests

COPY src/receita/app.py ./app.py

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
