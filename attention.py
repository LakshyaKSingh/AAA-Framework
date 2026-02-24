import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class BaseAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        # Using a unified projection for fair comparison
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        raise NotImplementedError

class FlashAttention(BaseAttention):
    def __init__(self, d_model: int):
        super().__init__(d_model)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        if context is None:
            context = x
        q = self.q_proj(x)
        k = self.k_proj(context)
        v = self.v_proj(context)
        
        # PyTorch built-in SDPA (uses FlashAttention backend if available)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.o_proj(out)

class SoftmaxAttention(BaseAttention):
    def __init__(self, d_model: int):
        super().__init__(d_model)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        if context is None:
            context = x
        q = self.q_proj(x)
        k = self.k_proj(context)
        v = self.v_proj(context)
        
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model)
        attn = F.softmax(scores, dim=-1)
        out = attn @ v
        return self.o_proj(out)

class RawSigmoidAttention(BaseAttention):
    def __init__(self, d_model: int):
        super().__init__(d_model)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        if context is None:
            context = x
        q = self.q_proj(x)
        k = self.k_proj(context)
        v = self.v_proj(context)
        
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model)
        attn = torch.sigmoid(scores)
        out = attn @ v
        return self.o_proj(out)

class NSIGAttention(BaseAttention):
    def __init__(self, d_model: int, top_k: int = 32, eps: float = 1e-6):
        super().__init__(d_model)
        self.top_k = top_k
        self.eps = eps

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        if context is None:
            context = x
            
        seq_len = context.size(-2)
        top_k = min(self.top_k, seq_len)
        
        q = self.q_proj(x)
        k = self.k_proj(context)
        v = self.v_proj(context)
        
        # Step 1: Normalize Q and K
        q_norm = q / (torch.norm(q, p=2, dim=-1, keepdim=True) + self.eps)
        k_norm = k / (torch.norm(k, p=2, dim=-1, keepdim=True) + self.eps)
        
        # Step 2: Compute relevance
        scores = (q_norm @ k_norm.transpose(-2, -1)) / math.sqrt(self.d_model)
        bias = -math.log(seq_len)
        scores = scores + bias
        relevance = torch.sigmoid(scores)
        
        # Step 3: Top-k selection per query
        if top_k < seq_len:
            topk_vals, topk_indices = torch.topk(relevance, k=top_k, dim=-1)
            mask = torch.zeros_like(relevance)
            mask.scatter_(dim=-1, index=topk_indices, src=topk_vals)
            relevance = mask
            
        # Step 4: Weighted sum
        raw_output = relevance @ v
        
        # Step 5: L2 normalize output vector
        output_norm = raw_output / (torch.norm(raw_output, p=2, dim=-1, keepdim=True) + self.eps)
        output = output_norm * math.sqrt(self.d_model)
        
        return self.o_proj(output)
