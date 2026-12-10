ARG PYTHON_VERSION=3.12
ARG DEBIAN_SUITE=bookworm

FROM python:${PYTHON_VERSION}-slim-${DEBIAN_SUITE}

ARG TORCH_VERSION
ARG FASTER_WHISPER_VERSION
ARG TRANSFORMERS_VERSION
ARG SENTENCEPIECE_VERSION
ARG PROTOBUF_VERSION
ARG HUGGINGFACE_HUB_VERSION
ARG AV_VERSION
ARG GOOGLE_CLOUD_SPEECH_VERSION
ARG LANGID_VERSION
ARG MODAL_VERSION
ARG WHISPER_MODEL
ARG NLLB_MODEL
ARG MODELS_DIR

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=${MODELS_DIR} \
    WHISPER_MODEL=${WHISPER_MODEL} \
    NLLB_MODEL=${NLLB_MODEL} \
    HF_HOME=${MODELS_DIR}/huggingface \
    HUGGINGFACE_HUB_CACHE=${MODELS_DIR}/huggingface \
    TORCH_HOME=${MODELS_DIR}/torch

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        "torch==${TORCH_VERSION}" \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
        "faster-whisper==${FASTER_WHISPER_VERSION}" \
        "transformers==${TRANSFORMERS_VERSION}" \
        "sentencepiece==${SENTENCEPIECE_VERSION}" \
        "protobuf==${PROTOBUF_VERSION}" \
        "huggingface_hub==${HUGGINGFACE_HUB_VERSION}" \
        "av==${AV_VERSION}" \
        "google-cloud-speech==${GOOGLE_CLOUD_SPEECH_VERSION}" \
        "langid==${LANGID_VERSION}" \
        "modal==${MODAL_VERSION}"

COPY app ./app

# Pre-download Whisper + NLLB into the image for offline-friendly runs
RUN mkdir -p "${MODELS_DIR}" \
    && python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8', download_root='${MODELS_DIR}/whisper')" \
    && python -c "from transformers import AutoModelForSeq2SeqLM, AutoTokenizer; AutoTokenizer.from_pretrained('${NLLB_MODEL}'); AutoModelForSeq2SeqLM.from_pretrained('${NLLB_MODEL}')"

ENTRYPOINT ["python", "-m", "app.cli"]
