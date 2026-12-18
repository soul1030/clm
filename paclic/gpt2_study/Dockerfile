# 旧コンテナはそのままに、研究室用の PyTorch を新イメージへ引き継ぐ。
ARG BASE_IMAGE=clm-gpt2-base:local
FROM ${BASE_IMAGE}

USER root
COPY requirements.txt /tmp/gpt2-study-requirements.txt
RUN /opt/clm/bin/python -m pip install --no-cache-dir -r /tmp/gpt2-study-requirements.txt \
    && /opt/clm/bin/python -m pip check \
    && /opt/clm/bin/python -c "import torch, peft, transformers, bert_score; assert torch.backends.cuda.is_built()"

USER gp23a118
WORKDIR /glm
ENV HF_HOME=/glm/cache/gpt2_study/hf \
    MPLCONFIGDIR=/glm/cache/gpt2_study/matplotlib \
    HF_HUB_DISABLE_TELEMETRY=1
CMD ["bash"]
