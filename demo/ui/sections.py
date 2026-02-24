import streamlit as st
import pandas as pd
import plotly.express as px
from services.compute import run_stability_simulation, extract_attention_heatmap, run_long_range_demo

def render_scaling_simulation(model_type: str, d_model: int, top_k: int):
    st.header("Sequence Scaling Simulation")
    st.markdown("Watch how the output behaves as we process longer and longer documents. A stable model stays flat. A broken model explodes upward.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Controls")
        max_seq = st.slider("Max Sequence Length to Simulate", min_value=128, max_value=8192, value=4096, step=128)
        
        if st.button("Run Stability Test", type="primary"):
            seq_lens = [128, 512, 1024, 2048, max_seq] if max_seq > 2048 else [128, 512, max_seq]
            
            with st.spinner(f"Simulating {model_type} up to {max_seq} tokens..."):
                results = run_stability_simulation(model_type, d_model, seq_lens, top_k)
                df = pd.DataFrame(results)
                
                st.session_state['scaling_results'] = df
                st.session_state['scaling_model'] = model_type
                
    with col2:
        if 'scaling_results' in st.session_state:
            df = st.session_state['scaling_results']
            model_name = st.session_state['scaling_model']
            
            st.subheader("Model Output Size vs Document Length")
            fig = px.line(df, x="Sequence Length", y="Output Norm", markers=True, 
                          title=f"{model_name} Stability")
            fig.update_layout(yaxis_title="Output Size (Magnitude)", xaxis_title="Document Length (Tokens)")
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(df.style.format({"Output Norm": "{:.2f}", "Runtime (ms)": "{:.2f}", "Memory Est (MB)": "{:.2f}"}))

def render_heatmap(model_type: str, d_model: int, top_k: int):
    st.header("Attention Sparsity Heatmap")
    st.markdown("This matrix shows which words are paying attention to other words. Dark blue means zero connection (sparse). Yellow means strong connection.")
    
    seq_len = st.slider("Visualization Matrix Size (Tokens)", min_value=16, max_value=128, value=64, step=16)
    
    with st.spinner("Generating attention matrix..."):
        attn_matrix = extract_attention_heatmap(model_type, seq_len, d_model, top_k)
        
        # Determine sparsity percentage
        zero_cells = (attn_matrix == 0.0).sum()
        total_cells = attn_matrix.size
        sparsity = (zero_cells / total_cells) * 100
        
        st.metric(label="Matrix Sparsity (Zero-connections)", value=f"{sparsity:.1f}%")
        
        fig = px.imshow(attn_matrix, 
                        color_continuous_scale="Viridis",
                        labels=dict(x="Key Tokens", y="Query Tokens", color="Attention Weight"),
                        title=f"{model_type} Attention Matrix ({seq_len}x{seq_len})")
        st.plotly_chart(fig, use_container_width=True)

def render_retrieval_demo(model_type: str, d_model: int, top_k: int):
    st.header("Long-Range Needle Retrieval")
    st.markdown("We place a distinct piece of information at the very start of a long document, and ask a question at the very end. Can the model reach back and 'retrieve' that single connection?")
    
    doc_length = st.select_slider("Select Document Complexity", options=[512, 1024, 2048, 4096])
    
    if st.button("Attempt Retrieval", type="secondary"):
        with st.spinner("Scanning document..."):
            res = run_long_range_demo(model_type, d_model, doc_length, top_k)
            
            if res['success']:
                st.success(f"✅ Success! The model successfully located the target information.")
            else:
                st.error(f"❌ Failed! The model lost the target in the noise.")
                
            st.markdown(f"**Attention placed on target:** {res['weight']:.6f} *(Expected random noise: {res['uniform']:.6f})*")
            
            # Show a simple bar chart of the last query's attention weights
            import numpy as np
            attn_vec = np.array(res['attn_vector'])
            
            # We don't want to plot 4096 bars. Plot the first 10, middle 10, last 10.
            if len(attn_vec) > 30:
                visual_vec = np.concatenate([attn_vec[:10], np.zeros(1), attn_vec[-10:]])
                x_labels = [f"Pos {i}" for i in range(10)] + ["..."] + [f"Pos {len(attn_vec)-10+i}" for i in range(10)]
            else:
                visual_vec = attn_vec
                x_labels = [f"Pos {i}" for i in range(len(attn_vec))]
                
            fig = px.bar(x=x_labels, y=visual_vec, title="Where did the final Question look?", labels={"x": "Document Position", "y": "Attention Strength"})
            st.plotly_chart(fig, use_container_width=True)
            

def render_summary_panel():
    st.header("Executive Summary")
    st.markdown("At-a-glance comparison matrix of the three core network primitives.")
    
    st.markdown("""
    | Metric | Softmax (Standard) | Raw Sigmoid | NSIG (AAA v2.0) |
    | :--- | :---: | :---: | :---: |
    | **Stable Output Magnitude** | ✅ | ❌ *(Explodes)* | ✅ |
    | **Information Sparsity** | ❌ *(Dense/Noisy)* | ✅ | ✅ *(Top-K filtered)* |
    | **Long-Range Context Limits** | Excellent | Fails on long-range | Excellent |
    | **Computational Overhead** | Baseline | Baseline | Baseline + TopK logic |
    
    *NSIG represents the first prototype demonstrating mathematically stable Sigmoid attention capable of dropping noise bounds without fracturing deep network gradients.*
    """)
