# PyTorchを入れるまでの行は、PACLIC再現環境（mainの paclic/dockerfile）と同じにする。
# 同じホストでmainのイメージをビルド済みなら、この部分のビルド結果を再利用できる。
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

ENV TZ=Asia/Tokyo PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=180

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv ca-certificates tzdata git curl wget \
    && ln -snf /usr/share/zoneinfo/Asia/Tokyo /etc/localtime \
    && echo Asia/Tokyo > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

# ベースイメージはCUDA 12.1を維持し、PyTorchはcu126版の配布パッケージを使用。
RUN python3 -m venv /opt/clm
ENV PATH="/opt/clm/bin:${PATH}"
RUN python -m pip install --no-cache-dir 'pip==25.2' \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 'torch==2.8.0+cu126'

# ここからGPT-2の実験用。コードはイメージに入れず、Composeでマウントする。
COPY requirements.txt /tmp/gpt2-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/gpt2-requirements.txt \
    && python -m pip check \
    && python -c "import torch, peft, transformers, bert_score; assert torch.version.cuda=='12.6' and torch.backends.cuda.is_built()"

ENV HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/glm/cache/gpt2_study/hf \
    MPLCONFIGDIR=/glm/cache/gpt2_study/matplotlib

ARG CLM_UID=1000
ARG CLM_GID=1000
RUN groupadd -g "$CLM_GID" gp23a118 \
    && useradd -m -u "$CLM_UID" -g "$CLM_GID" -s /bin/bash gp23a118 \
    && install -d -o gp23a118 -g gp23a118 /glm
ENV HOME=/home/gp23a118
WORKDIR /glm
USER gp23a118
CMD ["tail","-f","/dev/null"]
