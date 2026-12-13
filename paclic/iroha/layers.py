import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PolyActivation(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.a4 = nn.Parameter(torch.zeros(num_features))
        self.a3 = nn.Parameter(torch.zeros(num_features))
        self.a2 = nn.Parameter(torch.zeros(num_features))
        self.a1 = nn.Parameter(torch.ones(num_features))
        self.a0 = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('factorials', torch.tensor([1.0, 1.0, 1/2.0, 1/6.0, 1/24.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.factorials.to(x.dtype)
        y = self.a4 * f[4]
        y = y * x + self.a3 * f[3]
        y = y * x + self.a2 * f[2]
        y = y * x + self.a1 * f[1]
        y = y * x + self.a0 * f[0]
        return torch.where(x > 0, y, 0.0)

class SwiGLU(nn.Module):
    """
    SwiGLU: 高性能LLMで標準採用されているGated Linear Unit
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(x1) * x2))

class GELUMLP(nn.Module):
    """
    標準的なGELUパーセプトロン
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.gelu(self.w1(x))))

def get_activation_layer(d_model, d_ff, dropout, act_type='swiglu'):
    if act_type == 'swiglu': return SwiGLU(d_model, d_ff, dropout)
    return GELUMLP(d_model, d_ff, dropout)

class RMSNorm(nn.Module):
    """
    Root Mean Square Normalization
    (NaN回避のための FP32 キャスト実装版)
    """
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # 🌟 AMP(FP16)時の x.pow(2) によるオーバーフローを完全に防ぐため FP32 にキャストして分散を計算
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps).to(x.dtype) * self.weight

def get_norm_layer(d_model, norm_type='rmsnorm'):
    if norm_type == 'rmsnorm': return RMSNorm(d_model)
    return nn.LayerNorm(d_model)

class FactoredEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.projection = nn.Linear(embedding_dim, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.embedding(x)) * math.sqrt(self.d_model)

class FactoredLinear(nn.Module):
    def __init__(self, in_features: int, intermediate_features: int, out_features: int):
        super().__init__()
        self.linear1 = nn.Linear(in_features, intermediate_features, bias=False)
        self.linear2 = nn.Linear(intermediate_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.linear1(x))