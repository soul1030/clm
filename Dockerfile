FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/study/cache/gpt2_study/hf \
    MPLCONFIGDIR=/study/cache/gpt2_study/matplotlib \
    HOME=/tmp/gpt2-home

WORKDIR /study
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 'torch==2.8.0+cu126' \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check \
    && python -c "import torch, peft, transformers, bert_score; assert torch.backends.cuda.is_built()"

COPY gpt2_study/*.py ./gpt2_study/
COPY gpt2_study/configs/*.json gpt2_study/configs/*.yaml ./gpt2_study/configs/
COPY gpt2_study/tests/*.py ./gpt2_study/tests/
RUN mkdir -p runs cache /tmp/gpt2-home \
    && chown -R 1000:1000 runs cache /tmp/gpt2-home \
    && python -m gpt2_study.run plan

USER 1000:1000
CMD ["bash"]
