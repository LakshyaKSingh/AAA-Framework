import torch
import torch.nn as nn
import torch.optim as optim
import time
from typing import Dict, Any, List
from collections import defaultdict

from attention import SoftmaxAttention, RawSigmoidAttention, NSIGAttention, FlashAttention
from transformer import DummyModel

def test_output_magnitude_scaling(d_model: int = 128) -> Dict[str, Any]:
    """Test 1 — Output Magnitude Scaling Test"""
    seq_lens = [128, 512, 2048, 8192]
    models = {
        'Softmax': SoftmaxAttention(d_model),
        'FlashAttention': FlashAttention(d_model),
        'RawSigmoid': RawSigmoidAttention(d_model),
        'NSIG': NSIGAttention(d_model)
    }
    
    results = defaultdict(list)
    
    for length in seq_lens:
        x = torch.randn(1, length, d_model)
        for name, model in models.items():
            with torch.no_grad():
                out = model(x)
                norms = torch.norm(out, p=2, dim=-1)
                
                results[name].append({
                    'seq_len': length,
                    'mean_norm': norms.mean().item(),
                    'var_norm': norms.var().item() if length > 1 else 0.0,
                    'max_norm': norms.max().item()
                })
                
    return dict(results)

def test_gradient_stability(d_model: int = 128, steps: int = 200) -> Dict[str, Any]:
    """Test 2 — Gradient Stability Test"""
    vocab_size = 100
    seq_len = 64
    batch_size = 32
    
    attention_classes = {
        'Softmax': SoftmaxAttention,
        'FlashAttention': FlashAttention,
        'RawSigmoid': RawSigmoidAttention,
        'NSIG': NSIGAttention
    }
    
    results = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = torch.cuda.is_available()  # Only use AMP on CUDA
    
    for name, attn_class in attention_classes.items():
        model = DummyModel(vocab_size, d_model, attn_class).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler('cuda') if use_amp else None
        
        grad_norms = []
        losses = []
        
        for step in range(steps):
            optimizer.zero_grad()
            # Identity copy task
            x = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)
            target = x.clone()
            
            if use_amp:
                with torch.amp.autocast('cuda'):
                    logits = model(x)
                    loss = criterion(logits.view(-1, vocab_size), target.view(-1))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits.view(-1, vocab_size), target.view(-1))
                loss.backward()
                
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                optimizer.step()
            
            grad_norms.append(total_norm.item() if isinstance(total_norm, torch.Tensor) else total_norm)
            losses.append(loss.item())
            
        results[name] = {
            'grad_norms': grad_norms,
            'losses': losses
        }
        
    return results

def test_entropy_analysis(d_model: int = 128, seq_len: int = 512) -> Dict[str, Any]:
    """Test 3 — Entropy Analysis"""
    models = {
        'Softmax': SoftmaxAttention(d_model),
        'RawSigmoid': RawSigmoidAttention(d_model),
        'NSIG': NSIGAttention(d_model)
    }
    
    # We will compute the entropy by reading the raw attention scores/weights.
    # We need to hook into the models or reproduce the logic here for entropy tracking.
    # To keep code modular, we will duplicate the forward pass attention logic locally to grab weights.
    
    results = {}
    x = torch.randn(1, seq_len, d_model)
    
    for name, model in models.items():
        with torch.no_grad():
            q = model.q_proj(x)
            k = model.k_proj(x)
            
            if name == 'Softmax':
                scores = (q @ k.transpose(-2, -1)) / (d_model ** 0.5)
                attn = torch.softmax(scores, dim=-1)
            elif name == 'RawSigmoid':
                scores = (q @ k.transpose(-2, -1)) / (d_model ** 0.5)
                attn = torch.sigmoid(scores)
                # Normalize so it's a valid probability distribution for entropy
                attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
            elif name == 'NSIG':
                eps = getattr(model, 'eps', 1e-6)
                top_k = min(getattr(model, 'top_k', 32), seq_len)
                q_norm = q / (torch.norm(q, p=2, dim=-1, keepdim=True) + eps)
                k_norm = k / (torch.norm(k, p=2, dim=-1, keepdim=True) + eps)
                scores = (q_norm @ k_norm.transpose(-2, -1)) / (d_model ** 0.5)
                bias = -torch.log(torch.tensor(seq_len, dtype=torch.float32))
                relevance = torch.sigmoid(scores + bias)
                
                if top_k < seq_len:
                    topk_vals, topk_indices = torch.topk(relevance, k=top_k, dim=-1)
                    mask = torch.zeros_like(relevance)
                    mask.scatter_(dim=-1, index=topk_indices, src=topk_vals)
                    relevance = mask
                    
                attn = relevance / (relevance.sum(dim=-1, keepdim=True) + 1e-9)
            
            # Entropy = - sum p * log(p)
            entropy = - torch.sum(attn * torch.log(attn + 1e-9), dim=-1)
            
            results[name] = {
                'mean_entropy': entropy.mean().item(),
                'var_entropy': entropy.var().item() if seq_len > 1 else 0.0,
                'min_entropy': entropy.min().item(),
                'max_entropy': entropy.max().item()
            }
            
    return results

def test_long_range_retrieval(d_model: int = 128) -> Dict[str, Any]:
    """Test 4 — Long-Range Retrieval Task
    Synthetically test if attention can grab a distinct source token from position 0 to position N-1
    """
    seq_len = 1000
    vocab_size = 100
    
    attention_classes = {
        'Softmax': SoftmaxAttention,
        'FlashAttention': FlashAttention,
        'RawSigmoid': RawSigmoidAttention,
        'NSIG': NSIGAttention
    }
    
    results = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for name, attn_class in attention_classes.items():
        model = DummyModel(vocab_size, d_model, attn_class).to(device)
        # Force a token link (pos 0 -> pos N-1)
        x = torch.randint(0, vocab_size, (1, seq_len)).to(device)
        target_token = 42
        x[0, 0] = target_token
        
        # Test if standard backprop trains the context to retrieve from pos 0
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        
        success = False
        
        for step in range(100):
            optimizer.zero_grad()
            logits = model(x)
            
            # Predict the token 42 at the last position N-1
            last_pos_logits = logits[0, -1, :].unsqueeze(0)
            target = torch.tensor([target_token]).to(device)
            
            loss = criterion(last_pos_logits, target)
            loss.backward()
            optimizer.step()
            
            preds = torch.argmax(last_pos_logits, dim=-1)
            if preds.item() == target_token and loss.item() < 0.1:
                success = True
                break
                
        results[name] = {
            'success': success,
            'final_loss': loss.item()
        }
        
    return results

def test_synthetic_reasoning(d_model: int = 256, num_layers: int = 6, steps: int = 300) -> Dict[str, Any]:
    """Test 5 — Long-Context Synthetic Reasoning Benchmark (Phase 2)
    Trains a 6-layer model on an associative recall task.
    Sequence: [K1, V1, K2, V2, ... K_n, V_n, Query_K] -> Predict Query_V
    """
    vocab_size = 100
    seq_pairs = 120
    seq_len = seq_pairs * 2 + 1 
    batch_size = 16
    
    # Only test baseline vs NSIG for reasoning scaling
    attention_classes = {
        'FlashAttention': FlashAttention,
        'NSIG': NSIGAttention
    }
    
    results = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = torch.cuda.is_available()
    
    for name, attn_class in attention_classes.items():
        model = DummyModel(vocab_size, d_model, attn_class, num_layers=num_layers).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler('cuda') if use_amp else None
        
        losses = []
        
        for step in range(steps):
            optimizer.zero_grad()
            
            # Generate KV pairs
            keys = torch.randint(1, vocab_size, (batch_size, seq_pairs))
            vals = torch.randint(1, vocab_size, (batch_size, seq_pairs))
            
            x = torch.zeros(batch_size, seq_len, dtype=torch.long)
            target = torch.zeros(batch_size, dtype=torch.long)
            
            for b in range(batch_size):
                idx = 0
                for p in range(seq_pairs):
                    x[b, idx] = keys[b, p]
                    x[b, idx+1] = vals[b, p]
                    idx += 2
                    
                # Pick a random key to query
                query_idx = torch.randint(0, seq_pairs, (1,)).item()
                x[b, -1] = keys[b, query_idx]
                target[b] = vals[b, query_idx]
                
            x, target = x.to(device), target.to(device)
            
            if use_amp:
                with torch.amp.autocast('cuda'):
                    logits = model(x)
                    # We only care about predicting the final token out
                    final_logits = logits[:, -1, :]
                    loss = criterion(final_logits, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                final_logits = logits[:, -1, :]
                loss = criterion(final_logits, target)
                loss.backward()
                optimizer.step()
                
            losses.append(loss.item())
            
        results[name] = {
            'losses': losses
        }
        
    return results
