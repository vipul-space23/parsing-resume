# Resume parser service. Build:  docker build -t resume-parser .
# Run:                           docker run -p 8000:8000 resume-parser
# With the local LLM:            docker build --build-arg WITH_LLM=1 -t resume-parser-llm .
#                                docker run -p 8000:8000 -e CV_LLM_BACKEND=local resume-parser-llm
FROM python:3.11-slim

ARG WITH_LLM=0
ENV PYTHONUNBUFFERED=1 PORT=8000 CV_LLM_BACKEND=off HF_HOME=/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-llm.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$WITH_LLM" = "1" ]; then \
         pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-llm.txt; \
       fi

COPY cvparsing.py llm_refiner.py cv_insights.py app.py ./
COPY ui ./ui

RUN useradd --create-home appuser && mkdir -p /models && chown appuser /models
USER appuser
VOLUME /models
EXPOSE 8000
CMD ["sh", "-c", "waitress-serve --listen=0.0.0.0:${PORT} --threads=4 app:app"]
