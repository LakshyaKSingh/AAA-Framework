import streamlit as st
import os

from ui.sections import (
    render_scaling_simulation,
    render_heatmap,
    render_retrieval_demo,
    render_summary_panel
)

def main():
    st.set_page_config(page_title="AAA v2.0 Demonstration", layout="wide", initial_sidebar_state="expanded")
    
    # Add title and intro
    st.title("APEX Attention Architecture (AAA) v2.0")
    st.markdown("### A lightweight demonstration of NSIG Stability vs Standard Attention.")
    
    # ==========================
    # SECTION 1: Sidebar Controls
    # ==========================
    with st.sidebar:
        st.header("1. Global Settings")
        st.markdown("Select which neural mechanism you want to inspect.")
        
        model_type = st.selectbox(
            "Attention Primitive",
            ["Softmax", "Raw Sigmoid", "NSIG (AAA v2.0)"],
            index=2
        )
        
        d_model = st.selectbox(
            "Feature Dimension (Size of 'Brain')",
            [128, 256, 512],
            index=0
        )
        
        top_k = 32
        if model_type == "NSIG (AAA v2.0)":
            top_k = st.slider("NSIG Top-K Parameter", min_value=16, max_value=128, value=32, step=16)
            st.info(f"Top-{top_k} forces the network to only look at the {top_k} most important words, creating sparsity.")
            
        st.markdown("---")
        st.markdown("*Note: All demonstrations map to synthetic data running explicitly against the `e:\Codes\RCon\aaa_v2` local modules.*")

    # Layout into Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Scale & Stability", 
        "🔍 Sparsity Matrix", 
        "🎯 Needle Retrieval",
        "📋 Executive Summary"
    ])
    
    with tab1:
        render_scaling_simulation(model_type, d_model, top_k)
        
    with tab2:
        render_heatmap(model_type, d_model, top_k)
        
    with tab3:
        render_retrieval_demo(model_type, d_model, top_k)
        
    with tab4:
        render_summary_panel()

if __name__ == "__main__":
    main()
