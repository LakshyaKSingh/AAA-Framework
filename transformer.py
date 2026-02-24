import torch
import torch.nn as nn
from typing import Type

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, attention_class: Type[nn.Module], **attn_kwargs):
        super().__init__()
        self.attention = attention_class(d_model=d_model, **attn_kwargs)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class DummyModel(nn.Module):
    """A minimal transformer for identity/copy tasks."""
    def __init__(self, vocab_size: int, d_model: int, attention_class: Type[nn.Module], num_layers: int = 1, **attn_kwargs):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, attention_class, **attn_kwargs) for _ in range(num_layers)
        ])
        self.head = nn.Linear(d_model, vocab_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.embedding(x)
        for layer in self.layers:
            out = layer(out)
        logits = self.head(out)
        return logits
