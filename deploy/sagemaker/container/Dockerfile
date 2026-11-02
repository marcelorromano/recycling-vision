# SageMaker BYOC inference container for the waste detection model
# Build context: repository root (so we can COPY serve/inference.py)
#   docker build -f deploy/sagemaker/container/Dockerfile -t waste-inference .
FROM python:3.12-slim

WORKDIR /opt/program

# System deps required by OpenCV (image codecs)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY deploy/sagemaker/container/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY deploy/sagemaker/container/app.py ./app.py
COPY serve/inference.py ./serve/inference.py

# SageMaker mounts the model artifact here
ENV SAGEMAKER_MODEL_DIR=/opt/ml/model
ENV PYTHONUNBUFFERED=1

# SageMaker's BYOC contract: for a custom container it runs
#     docker run <image> serve
# so an executable named "serve" must exist on the PATH. Without it the
# endpoint fails with:
#     Model entrypoint executable "serve" was not found in container PATH
# It cannot live in /opt/program: that directory already contains ./serve
# (the inference core copied from the repo). /usr/local/bin is on the PATH.
# NOTE: CreateModel has no Entrypoint field, so this file is the ONLY way to
# satisfy the contract.
RUN printf '#!/bin/sh\nexec uvicorn app:app --host 0.0.0.0 --port 8080\n' > /usr/local/bin/serve \
    && chmod +x /usr/local/bin/serve

EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
