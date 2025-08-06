import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import einops
from einops import rearrange

try:
    from flash_attn import flash_attn_func
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False

class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout_rate: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, value)
        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout_rate: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        batch_size = query.size(0)
        
        # Linear transformations and split into heads
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        if mask is not None:
            mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
        
        # Apply attention
        attn_output = self.attention(Q, K, V, mask)
        
        # Concatenate heads and put through final linear layer
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        output = self.w_o(attn_output)
        return self.dropout(output)

class FlashAttentionWrapper(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout_rate: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        
        if FLASH_ATTN_AVAILABLE and x.is_cuda:
            try:
                qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
                q, k, v = qkv.permute(2, 0, 1, 3, 4)
                
                # Flash attention expects (batch, seqlen, nheads, headdim)
                q = q.transpose(1, 2)  # (B, N, num_heads, head_dim)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)
                
                out = flash_attn_func(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)
                out = out.reshape(B, N, C)
                
            except Exception:
                # Fallback to standard attention
                out = self._standard_attention(x, B, N, C)
        else:
            out = self._standard_attention(x, B, N, C)
            
        return self.proj(out)
    
    def _standard_attention(self, x: torch.Tensor, B: int, N: int, C: int) -> torch.Tensor:
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out

class CrossModalAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout_rate: float = 0.1):
        super().__init__()
        self.text_proj = nn.Linear(d_model, d_model)
        self.image_proj = nn.Linear(d_model, d_model)
        self.attention = MultiHeadAttention(d_model, num_heads, dropout_rate)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Text attending to image
        text_proj = self.text_proj(text_features)
        image_proj = self.image_proj(image_features)
        
        text_attended = self.attention(text_proj, image_proj, image_proj)
        text_output = self.norm1(text_features + text_attended)
        
        # Image attending to text
        image_attended = self.attention(image_proj, text_proj, text_proj)
        image_output = self.norm2(image_features + image_attended)
        
        return text_output, image_output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]

class AttentionPooling(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.attention = nn.Linear(d_model, 1)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (batch_size, seq_len, d_model)
        attention_weights = self.attention(x).squeeze(-1)  # (batch_size, seq_len)
        
        if mask is not None:
            attention_weights = attention_weights.masked_fill(mask == 0, -1e9)
            
        attention_weights = F.softmax(attention_weights, dim=-1)
        
        # Weighted sum
        output = torch.sum(x * attention_weights.unsqueeze(-1), dim=1)
        return output 