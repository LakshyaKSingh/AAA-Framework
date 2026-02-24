import torch
import time
from attention import SoftmaxAttention, RawSigmoidAttention, NSIGAttention, FlashAttention

def run_benchmarks(d_model: int = 128, seq_len: int = 4096, batch_size: int = 4) -> dict:
    models = {
        'Softmax': SoftmaxAttention(d_model),
        'FlashAttention': FlashAttention(d_model),
        'RawSigmoid': RawSigmoidAttention(d_model),
        'NSIG': NSIGAttention(d_model)
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(batch_size, seq_len, d_model).to(device)
    results = {}
    
    for name, model in models.items():
        model = model.to(device)
        # Warmup
        for _ in range(3):
            _ = model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        # Time
        start_time = time.time()
        for _ in range(10):
            _ = model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()
        forward_time = (end_time - start_time) / 10.0
        
        # Flops (rough estimate for QK^T + AV)
        # Q(B, L, D) @ K^T(B, D, L) -> (B, L, L) => B * L * L * D flops
        # A(B, L, L) @ V(B, L, D) -> (B, L, D) => B * L * L * D flops
        flops = 2 * batch_size * (seq_len ** 2) * d_model
        
        measurements = {
            'forward_pass_ms': forward_time * 1000,
            'approx_gflops': (flops / 1e9) / (forward_time + 1e-9)
        }
        
        if name == 'NSIG':
            # Measure top-k overhead
            start_time = time.time()
            relevance = torch.rand(batch_size, seq_len, seq_len).to(device)
            top_k = min(32, seq_len)
            for _ in range(10):
                topk_vals, topk_indices = torch.topk(relevance, k=top_k, dim=-1)
                mask = torch.zeros_like(relevance)
                mask.scatter_(dim=-1, index=topk_indices, src=topk_vals)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_time = time.time()
            topk_time = (end_time - start_time) / 10.0
            measurements['topk_overhead_ms'] = topk_time * 1000
            
        results[name] = measurements
        
    return results
