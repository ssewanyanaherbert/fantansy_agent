FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install fastapi "uvicorn[standard]" httpx pyyaml playwright \
 && playwright install --with-deps chromium

COPY scraper_service/ /app/scraper_service/
COPY config/scraper_sites.yaml /app/config/scraper_sites.yaml

EXPOSE 8100
CMD ["uvicorn", "scraper_service.main:app", "--host", "0.0.0.0", "--port", "8100", "--workers", "1"]
