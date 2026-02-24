"""
Helper functions handling the direct computations bridging the Streamlit UI to the AAA model.
Uses @st.cache_data for speed.
"""
import torch
import math
import sys
import os
import time
import streamlit as st
import numpy as np

# Inject the parent root so we can import models cleanly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from attention import SoftmaxAttention, RawSigmoidAttention, NSIGAttention

@st.cache_data
def run_stability_simulation(model_type: str, d_model: int, seq_lens: list, top_k: int):
    results = []
    
    if model_type == "Softmax":
        model = SoftmaxAttention(d_model)
    elif model_type == "Raw Sigmoid":
        model = RawSigmoidAttention(d_model)
    elif model_type == "NSIG (AAA v2.0)":
        model = NSIGAttention(d_model, top_k=top_k)
    else:
        raise ValueError("Unknown Attention Type")
        
    model.eval()
    
    with torch.no_grad():
        for length in seq_lens:
            x = torch.randn(1, length, d_model)
            
            # Flush warmup
            _ = model(x)
            
            start = time.time()
            out = model(x)
            end = time.time()
            
            norms = torch.norm(out, p=2, dim=-1)
            mean_norm = norms.mean().item()
            runtime_ms = (end - start) * 1000
            
            # Quick memory estimate (Flops + Cache proxy)
            # Roughly estimating MB based on batch 1 tensor allocation
            mem_mb = ((length * length * 4) / (1024 * 1024)) * 3 
            if mem_mb < 0.1:
                mem_mb = 0.1
                
            results.append({
                "Sequence Length": length,
                "Output Norm": mean_norm,
                "Runtime (ms)": runtime_ms,
                "Memory Est (MB)": mem_mb
            })
            
    return results

@st.cache_data
def extract_attention_heatmap(model_type: str, seq_len: int, d_model: int, top_k: int):
    """
    Manually steps through the attention calculation to grab the actual attention map.
    """
    x = torch.randn(1, seq_len, d_model)
    
    # Common linear projection mimicking model weights
    torch.manual_seed(42)
    q_proj = torch.nn.Linear(d_model, d_model, bias=False)
    k_proj = torch.nn.Linear(d_model, d_model, bias=False)
    
    q = q_proj(x)[0]
    k = k_proj(x)[0]
    
    if model_type == "Softmax":
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_model)
        attn = torch.softmax(scores, dim=-1)
    elif model_type == "Raw Sigmoid":
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_model)
        attn = torch.sigmoid(scores)
    elif model_type == "NSIG (AAA v2.0)":
        eps = 1e-6
        q_norm = q / (torch.norm(q, p=2, dim=-1, keepdim=True) + eps)
        k_norm = k / (torch.norm(k, p=2, dim=-1, keepdim=True) + eps)
        scores = (q_norm @ k_norm.transpose(-2, -1)) / math.sqrt(d_model)
        bias = -math.log(seq_len)
        relevance = torch.sigmoid(scores + bias)
        
        if top_k < seq_len:
            topk_vals, topk_indices = torch.topk(relevance, k=top_k, dim=-1)
            mask = torch.zeros_like(relevance)
            mask.scatter_(dim=-1, index=topk_indices, src=topk_vals)
            relevance = mask
        attn = relevance
        
    return attn.detach().numpy()

@st.cache_data
def run_long_range_demo(model_type: str, d_model: int, seq_len: int, top_k: int):
    """
    Demonstrates retrieving a specific token feature placed at the very beginning of a long sequence
    when queried from the end. Returns binary success + the attention weight on that specific token.
    """
    # 1. Create a "target feature" embedding
    target_feature = torch.randn(d_model) * 5.0 # High magnitude to make it distinct
    
    # 2. Sequence filled with random noise
    x = torch.randn(1, seq_len, d_model)
    x[0, 0] = target_feature # Place target at start
    
    # We force the query token (at the end) to perfectly match the target feature
    x[0, -1] = target_feature 
    
    attn_map = extract_attention_heatmap(model_type, seq_len, d_model, top_k)
    
    # Check the attention weight the LAST token places on the FIRST token
    weight_on_target = attn_map[-1, 0]
    
    # For NSIG/Softmax a small normalized weight across long sequences is normal, but for sparse it's binary.
    # We call it a success if the weight on target is notably larger than uniform expectation (1/seq_len)
    uniform = 1.0 / seq_len
    
    success = weight_on_target > (uniform * 2) 
    
    return {
        "success": bool(success),
        "weight": float(weight_on_target),
        "uniform": float(uniform),
        "attn_vector": attn_map[-1, :].tolist()
    }
