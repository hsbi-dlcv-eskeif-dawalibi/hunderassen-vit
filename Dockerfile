# CPU environment for training, evaluation and tests. The dataset and model weights are downloaded at run time.
# For GPU runs use the setup from the README (make setup) instead.
FROM python:3.11-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 make \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .
RUN useradd --create-home student && chown student:student /app
COPY --chown=student:student Makefile ./
COPY --chown=student:student configs ./configs
COPY --chown=student:student scripts ./scripts
ENV MPLBACKEND=Agg
USER student
CMD ["make", "help"]
