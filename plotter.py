import matplotlib.pyplot as plt
from typing import Dict, Any

def plot_norm_scaling(results: Dict[str, Any], output_path: str = "norm_scaling.png"):
    plt.figure(figsize=(10, 6))
    for model_name, data in results.items():
        seq_lens = [item['seq_len'] for item in data]
        mean_norms = [item['mean_norm'] for item in data]
        
        plt.plot(seq_lens, mean_norms, marker='o', label=model_name)
        
    plt.xscale('log')
    plt.xlabel('Sequence Length')
    plt.ylabel('Mean Output Norm')
    plt.title('Output Magnitude Scaling with Sequence Length')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()

def plot_gradient_stability(results: Dict[str, Any], output_path: str = "gradient_stability.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    for model_name, data in results.items():
        grad_norms = data['grad_norms']
        losses = data['losses']
        
        ax1.plot(grad_norms, label=model_name, alpha=0.7)
        ax2.plot(losses, label=model_name, alpha=0.7)
        
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Gradient Norm')
    ax1.set_title('Gradient Norms over Training Steps')
    ax1.legend()
    ax1.set_yscale('log')
    ax1.grid(True)
    
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Loss')
    ax2.set_title('Training Loss over Steps')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_entropy_comparison(results: Dict[str, Any], output_path: str = "entropy_comparison.png"):
    plt.figure(figsize=(8, 6))
    models = list(results.keys())
    means = [results[m]['mean_entropy'] for m in models]
    variances = [results[m]['var_entropy'] for m in models]
    
    plt.bar(models, means, yerr=[v**0.5 for v in variances], capsize=10, alpha=0.8)
    plt.ylabel('Mean Attention Entropy')
    plt.title('Self-Attention Entropy per Model (Seq Length = 512)')
    plt.grid(axis='y')
    
    plt.savefig(output_path)
    plt.close()

def plot_loss_vs_steps_compare(results: Dict[str, Any], output_path: str = "reasoning_loss.png"):
    plt.figure(figsize=(10, 6))
    for model_name, data in results.items():
        losses = data['losses']
        plt.plot(losses, label=model_name, alpha=0.8)
        
    plt.xlabel('Training Step')
    plt.ylabel('Loss (CrossEntropy)')
    plt.title('Associative Recall Reasoning Task (6-Layer Model)')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()
