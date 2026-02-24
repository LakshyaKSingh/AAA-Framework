import os
import json
from utils import set_seed
from experiments import (
    test_output_magnitude_scaling,
    test_gradient_stability,
    test_entropy_analysis,
    test_long_range_retrieval,
    test_synthetic_reasoning
)
from benchmark import run_benchmarks
from plotter import (
    plot_norm_scaling,
    plot_gradient_stability,
    plot_entropy_comparison,
    plot_loss_vs_steps_compare
)

def main():
    print("Setting random seed for reproducibility...")
    set_seed(42)
    
    # Create output directory for plots if not exists
    os.makedirs("results", exist_ok=True)
    
    print("Running Test 1: Output Magnitude Scaling...")
    res1 = test_output_magnitude_scaling()
    plot_norm_scaling(res1, "results/norm_scaling.png")
    print("Test 1 Complete. Plot saved to results/norm_scaling.png")
    
    print("Running Test 2: Gradient Stability...")
    res2 = test_gradient_stability()
    plot_gradient_stability(res2, "results/gradient_stability.png")
    print("Test 2 Complete. Plot saved to results/gradient_stability.png")
    
    print("Running Test 3: Entropy Analysis...")
    res3 = test_entropy_analysis()
    plot_entropy_comparison(res3, "results/entropy_comparison.png")
    print("Test 3 Complete. Plot saved to results/entropy_comparison.png")
    
    print("Running Test 4: Long-Range Retrieval...")
    res4 = test_long_range_retrieval()
    for name, data in res4.items():
        print(f"  {name}: Success = {data['success']}, Final Loss = {data['final_loss']:.4f}")
    print("Test 4 Complete.")
    
    print("Running Test 5: Synthetic Reasoning (6-Layer Associative Recall)...")
    res5 = test_synthetic_reasoning()
    plot_loss_vs_steps_compare(res5, "results/reasoning_loss.png")
    print("Test 5 Complete. Plot saved to results/reasoning_loss.png")
    
    print("Running Benchmarks...")
    bench_res = run_benchmarks()
    # Pretty print benchmark results
    print(json.dumps(bench_res, indent=2))
    print("Benchmarking Complete.")
    
    # Save the raw numerical results
    with open("results/all_results.json", "w") as f:
        json.dump({
            "test_1_scaling": res1,
            "test_3_entropy": res3,
            "test_4_retrieval": res4,
            "test_5_reasoning": res5,
            "benchmarks": bench_res
        }, f, indent=2)

if __name__ == "__main__":
    main()
