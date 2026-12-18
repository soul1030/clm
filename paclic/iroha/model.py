import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.checkpoint import checkpoint
from layers import FactoredEmbedding, FactoredLinear, get_norm_layer, get_activation_layer

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(1) 
    sin = sin.unsqueeze(0).unsqueeze(1)
    cos = torch.cat((cos, cos), dim=-1) 
    sin = torch.cat((sin, sin), dim=-1) 
    q_rope = q * cos + rotate_half(q) * sin
    k_rope = k * cos + rotate_half(k) * sin
    return q_rope, k_rope

class Attention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, use_factored, attn_dim=0, dropout=0.1, theta=10000.0, rope_position_scale=1.0, max_seq_len=8192):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.num_query_groups = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.dropout = nn.Dropout(dropout)
        self.theta = theta
        self.rope_position_scale = rope_position_scale

        out_q = n_heads * self.head_dim
        out_kv = n_kv_heads * self.head_dim

        if use_factored:
            self.Wq = FactoredLinear(d_model, attn_dim, out_q)
            self.Wk = FactoredLinear(d_model, attn_dim, out_kv)
            self.Wv = FactoredLinear(d_model, attn_dim, out_kv)
        else:
            self.Wq = nn.Linear(d_model, out_q, bias=False)
            self.Wk = nn.Linear(d_model, out_kv, bias=False)
            self.Wv = nn.Linear(d_model, out_kv, bias=False)
        
        self.Wo = nn.Linear(out_q, d_model, bias=False)

        inv_freq = torch.exp(-math.log(self.theta) * (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32) * self.rope_position_scale
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)

    def forward(self, x, past_kv=None, use_cache=False):
        batch_size, seq_len, _ = x.shape
        q, k, v = self.Wq(x), self.Wk(x), self.Wv(x)

        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        pos_offset = past_kv[0].size(2) if (use_cache and past_kv) else 0
        cos = self.cos_cached[pos_offset : pos_offset + seq_len].to(x.dtype)
        sin = self.sin_cached[pos_offset : pos_offset + seq_len].to(x.dtype)
        
        q, k_new = apply_rope(q, k, cos, sin)

        present_kv = None
        if use_cache:
            if past_kv is not None:
                past_k, past_v = past_kv
                k = torch.cat((past_k, k_new), dim=2)
                v = torch.cat((past_v, v), dim=2)
            else:
                k, v = k_new, v
            present_kv = (k, v)
        else:
            k, v = k_new, v
        
        if self.num_query_groups > 1:
            k = k.repeat_interleave(self.num_query_groups, dim=1)
            v = v.repeat_interleave(self.num_query_groups, dim=1)

        output = F.scaled_dot_product_attention(
            q, k, v, 
            # Original generation omitted masking during prompt prefill.
            # Training and non-cached MCQ always remain causal.
            is_causal=(not use_cache or (past_kv is None and not getattr(self, "original_prefill", False))),
            dropout_p=self.dropout.p if self.training else 0.0
        )
        output = output.transpose(1, 2)
        return self.Wo(output.contiguous().view(batch_size, seq_len, -1)), present_kv

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff, use_factored_attn, attn_dim, dropout, 
                 theta=10000.0, rope_position_scale=1.0, max_seq_len=8192, 
                 norm_type='rmsnorm', act_type='swiglu'):
        super().__init__()
        self.attention = Attention(d_model, n_heads, n_kv_heads, use_factored_attn, attn_dim, dropout, theta, rope_position_scale, max_seq_len)
        self.feed_forward = get_activation_layer(d_model, d_ff, dropout, act_type)
        self.ln1 = get_norm_layer(d_model, norm_type)
        self.ln2 = get_norm_layer(d_model, norm_type)
        
    def forward(self, x, past_kv=None, use_cache=False):
        attn_out, present_kv = self.attention(self.ln1(x), past_kv, use_cache)
        x = x + attn_out
        x = x + self.feed_forward(self.ln2(x))
        return x, present_kv

class LanguageModel(nn.Module):
    def __init__(self, config, vocab_size, theta=10000.0):
        super().__init__()
        self.config = config 
        self.d_model = config.D_MODEL
        self.weight_tying = getattr(config, 'WEIGHT_TYING', True)
        rope_scale = getattr(config, 'ROPE_POSITION_SCALE', 1.0)
        max_seq_len = getattr(config, 'SEQ_LEN', 1024) * 2
        
        ffn_mult = getattr(config, 'FFN_MULTIPLIER', 4.0)
        d_ff = int(config.D_MODEL * ffn_mult)
        use_factored_emb = config.MODEL_TYPE in ['emb_factored', 'full_factored', 'emb_factor']
        use_factored_attn = config.MODEL_TYPE in ['attn_factored', 'full_factored']
        self.vocab_size = vocab_size 
        
        if use_factored_emb:
            self.embedding = FactoredEmbedding(vocab_size, config.EMBEDDING_DIM, config.D_MODEL)
            self.output_projection = nn.Linear(config.D_MODEL, config.EMBEDDING_DIM, bias=False)
        else:
            self.embedding = nn.Embedding(vocab_size, config.D_MODEL)
            self.output_projection = None

        norm_type = getattr(config, 'NORM_TYPE', 'rmsnorm')
        act_type = getattr(config, 'ACTIVATION_TYPE', 'swiglu')

        self.layers = nn.ModuleList([
            TransformerBlock(
                config.D_MODEL, config.N_HEADS, config.N_KV_HEADS, d_ff, 
                use_factored_attn, config.ATTN_INTERMEDIATE_DIM, config.DROPOUT, 
                theta, rope_scale, max_seq_len, norm_type, act_type
            )
            for _ in range(config.N_LAYERS)
        ])
        
        self.final_norm = get_norm_layer(config.D_MODEL, norm_type)
        
        if not self.weight_tying:
            if self.output_projection:
                self.lm_head = nn.Linear(config.EMBEDDING_DIM, vocab_size, bias=False)
            else:
                self.lm_head = nn.Linear(config.D_MODEL, vocab_size, bias=False)

        # 🌟 Step 0 での NaN (数値爆発) を完全に防ぐための堅牢な標準正規化初期化
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        FactoredLinear などが重なった際に分散が爆発し、ステップ0で即座に NaN になるのを防ぐ
        GPT-2 スタンダードの安全な重み初期化 (std=0.02)
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def resize_token_embeddings(self, new_vocab_size):
        old_vocab_size = self.vocab_size
        if new_vocab_size <= old_vocab_size: return
        self.vocab_size = new_vocab_size
        with torch.no_grad():
            if hasattr(self.embedding, 'embedding'):
                old_emb = self.embedding.embedding.weight.data
                avg_emb = old_emb.mean(dim=0, keepdim=True)
                new_emb = torch.cat([old_emb, avg_emb.repeat(new_vocab_size - old_vocab_size, 1)], dim=0)
                self.embedding.embedding = nn.Embedding(new_vocab_size, self.config.EMBEDDING_DIM)
                self.embedding.embedding.weight.data = new_emb
                self.embedding.embedding.num_embeddings = new_vocab_size
            else:
                old_emb = self.embedding.weight.data
                avg_emb = old_emb.mean(dim=0, keepdim=True)
                new_emb = torch.cat([old_emb, avg_emb.repeat(new_vocab_size - old_vocab_size, 1)], dim=0)
                self.embedding = nn.Embedding(new_vocab_size, self.config.D_MODEL)
                self.embedding.weight.data = new_emb
                self.embedding.num_embeddings = new_vocab_size
                
            if not getattr(self.config, 'WEIGHT_TYING', True) and getattr(self, 'lm_head', None):
                old_head = self.lm_head.weight.data
                avg_head = old_head.mean(dim=0, keepdim=True)
                new_head = torch.cat([old_head, avg_head.repeat(new_vocab_size - old_vocab_size, 1)], dim=0)
                in_features = self.lm_head.in_features
                self.lm_head = nn.Linear(in_features, new_vocab_size, bias=False)
                self.lm_head.weight.data = new_head

    def forward(self, src, past_kv_caches=None, use_cache=False):
        x = self.embedding(src) if isinstance(self.embedding, FactoredEmbedding) else self.embedding(src) * math.sqrt(self.d_model)
        present_kv_caches = [] if use_cache else None
        use_ckpt = getattr(self.config, 'USE_GRAD_CHECKPOINT', False)

        for i, layer in enumerate(self.layers):
            past_kv = past_kv_caches[i] if (past_kv_caches and i < len(past_kv_caches)) else None
            
            if self.training and not use_cache and use_ckpt and x.requires_grad:
                def create_custom_forward(block):
                    def custom_forward(h): return block(h, None, False)[0]
                    return custom_forward
                x = checkpoint(create_custom_forward(layer), x, use_reentrant=False)
                present_kv = None
            else:
                x, present_kv = layer(x, past_kv, use_cache)
            
            if present_kv_caches is not None: present_kv_caches.append(present_kv)

        x = self.final_norm(x)
        if self.weight_tying:
            logits = F.linear(self.output_projection(x) if self.output_projection else x, self.embedding.embedding.weight if hasattr(self.embedding, 'embedding') else self.embedding.weight)
        else:
            logits = self.lm_head(self.output_projection(x) if self.output_projection else x)
            
        return logits, present_kv_caches

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens, temperature=0.8, top_k=50, top_p=0.9, 
                 repetition_penalty=1.2, presence_penalty=0.6, frequency_penalty=0.4, 
                 no_repeat_ngram_size=3, eos_token_id=None):
        self.eval()
        generated = prompt_ids
        kv_caches = [None] * len(self.layers)
        
        for _ in range(max_new_tokens):
            inputs = generated if kv_caches[0] is None else generated[:, -1:]
            logits, kv_caches = self.forward(inputs, past_kv_caches=kv_caches, use_cache=True)
            last_logits = logits[:, -1, :].clone()
            
            if no_repeat_ngram_size > 0 and generated.size(1) >= no_repeat_ngram_size:
                for b_idx in range(generated.size(0)):
                    gen_seq = generated[b_idx].tolist()
                    ngram_context = tuple(gen_seq[-(no_repeat_ngram_size - 1):])
                    for i in range(len(gen_seq) - no_repeat_ngram_size + 1):
                        if ngram_context == tuple(gen_seq[i : i + no_repeat_ngram_size - 1]):
                            last_logits[b_idx, gen_seq[i + no_repeat_ngram_size - 1]] = -float('Inf')

            for b_idx in range(generated.size(0)):
                unique_tokens, counts = torch.unique(generated[b_idx], return_counts=True)
                scores = last_logits[b_idx, unique_tokens]
                if repetition_penalty != 1.0:
                    scores = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
                scores = scores - (counts.float() * frequency_penalty) - presence_penalty
                last_logits[b_idx].scatter_(0, unique_tokens, scores)
            
            last_logits /= (temperature if temperature > 0 else 1e-5)
            
            if top_k and top_k > 0:
                v, _ = torch.topk(last_logits, min(top_k, last_logits.size(-1)))
                last_logits[last_logits < v[:, [-1]]] = -float('Inf')
                
            if top_p and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(last_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                for i in range(sorted_indices_to_remove.size(0)):
                    last_logits[i, sorted_indices[i][sorted_indices_to_remove[i]]] = -float('Inf')
            
            probs = F.softmax(last_logits, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            if probs.sum() == 0: probs = torch.ones_like(probs) / probs.size(-1)
                
            next_token = torch.multinomial(probs, 1)
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id and next_token.item() == eos_token_id: break
                
        return generated
