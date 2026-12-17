# Resume parser service. Build:  docker build -t resume-parser .
# Run:                           docker run -p 8000:8000 resume-parser
# With the local LLM:            docker build --build-arg WITH_LLM=1 -t resume-parser-llm .
#                                docker run -p 8000:8000 -e CV_LLM_BACKEND=local resume-parser-llm
# With the Docling fallback:     docker build --build-arg WITH_DOCLING=1 -t resume-parser-docling .
FROM python:3.11-slim

ARG WITH_LLM=0
ARG WITH_DOCLING=0
ENV PYTHONUNBUFFERED=1 PORT=8000 CV_LLM_BACKEND=off CV_EXTRACTOR=auto HF_HOME=/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
    && if [ "$WITH_DOCLING" = "1" ]; then \
         apt-get install -y --no-install-recommends libgl1 libglib2.0-0; \
       fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-llm.txt requirements-docling.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$WITH_LLM" = "1" ]; then \
         pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-llm.txt; \
       fi \
    && if [ "$WITH_DOCLING" = "1" ]; then \
         pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-docling.txt; \
       fi

COPY cvparsing.py docling_extractor.py llm_refiner.py cv_insights.py app.py section_classifier.py section_headings.json languages.json resume_tables.py table_headers.json ./
COPY ui ./ui

RUN useradd --create-home appuser && mkdir -p /models && chown appuser /models
USER appuser
VOLUME /models
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
