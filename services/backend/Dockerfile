FROM python:3.12-slim
WORKDIR /terminal
COPY services/backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY services/backend services/backend
COPY shared shared
CMD ["uvicorn","services.backend.app.main:app","--host","0.0.0.0","--no-proxy-headers"]
