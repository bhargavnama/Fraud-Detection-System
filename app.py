import streamlit as st
import pandas as pd
import numpy as np
import torch
import json
import plotly.express as px
import plotly.graph_objects as go
import time
import os

from data_generator import generate_synthetic_data, prepare_sequential_datasets
from models import DenseModel, LSTMModel, LSTMAttentionModel, train_model, evaluate_model

# Page config - Page title, wide layout, no sidebar by default
st.set_page_config(
    page_title="GuardianAI - Sequential Fraud Intelligence System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Category mapping
CAT_MAP = {
    0: "Groceries",
    1: "Gas Station",
    2: "Dining",
    3: "Online Shopping",
    4: "Cash Withdrawal",
    5: "Online Gaming"
}
CAT_COLORS = {
    0: "#38BDF8", # sky blue
    1: "#FBBF24", # amber
    2: "#34D399", # emerald
    3: "#A78BFA", # violet
    4: "#F87171", # rose
    5: "#F472B6"  # pink
}

# ==========================================
# CUSTOM CSS FOR SLICK PREMIUM DESIGN
# ==========================================
st.markdown("""
<style>
    /* Completely hide sidebar and collapse button */
    [data-testid="sidebar"] {
        display: none;
    }
    [data-testid="collapsedControl"] {
        display: none;
    }
    
    /* General body & canvas background override */
    .stApp {
        background-color: #0B0F19;
        color: #F8FAFC;
    }
    
    /* Header layout styling */
    .header-container {
        background: linear-gradient(135deg, #1E1B4B 0%, #0F172A 100%);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 16px;
        padding: 30px;
        margin-bottom: 30px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }
    
    .header-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        font-size: 38px;
        background: linear-gradient(to right, #818CF8, #34D399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    
    .header-subtitle {
        color: #94A3B8;
        font-size: 16px;
    }
    
    /* Glassmorphic tab selection styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: #111827;
        padding: 10px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: transparent;
        border-radius: 8px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 15px;
        border: none;
        padding: 0px 24px;
        transition: all 0.2s ease-in-out;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: #F8FAFC;
        background-color: rgba(255, 255, 255, 0.03);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.35);
    }
    
    /* Container/Card styles */
    .custom-card, [data-testid="stVerticalBlockBorder"] {
        background-color: #111827 !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
        padding: 24px !important;
        margin-bottom: 20px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2) !important;
    }
    
    .card-title {
        font-weight: 700;
        font-size: 18px;
        color: #F1F5F9;
        margin-bottom: 15px;
        border-left: 4px solid #6366F1;
        padding-left: 10px;
    }
    
    /* Metrics grids */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 20px;
        margin-bottom: 25px;
    }
    
    .kpi-card {
        background: #1E293B;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    
    .kpi-label {
        font-size: 13px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 5px;
    }
    
    .kpi-value {
        font-size: 28px;
        font-weight: 700;
    }
    
    .kpi-value.cyan { color: #38BDF8; }
    .kpi-value.green { color: #34D399; }
    .kpi-value.rose { color: #F87171; }
    .kpi-value.indigo { color: #818CF8; }
    
    /* Attention visualization flow nodes */
    .attn-flow-container {
        display: flex;
        justify-content: space-between;
        align-items: stretch;
        margin: 20px 0;
        gap: 10px;
    }
    
    .attn-step-node {
        flex: 1;
        background-color: #1E293B;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 15px;
        text-align: center;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: all 0.3s ease;
    }
    
    .attn-step-header {
        font-size: 12px;
        color: #94A3B8;
        font-weight: 600;
        margin-bottom: 8px;
    }
    
    .attn-step-amount {
        font-size: 18px;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 5px;
    }
    
    .attn-step-badge {
        font-size: 11px;
        padding: 3px 6px;
        border-radius: 4px;
        font-weight: 600;
        display: inline-block;
        margin: 5px auto;
        color: #0F172A;
    }
    
    .attn-weight-bar-bg {
        width: 100%;
        background-color: #334155;
        height: 6px;
        border-radius: 3px;
        margin-top: 10px;
        overflow: hidden;
    }
    
    .attn-weight-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #6366F1, #818CF8);
        border-radius: 3px;
    }
    
    .attn-pct-text {
        font-size: 12px;
        font-weight: 700;
        color: #818CF8;
        margin-top: 5px;
    }
    
    /* Simulator status indicators */
    .status-badge {
        padding: 6px 12px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 14px;
        display: inline-block;
    }
    .status-safe {
        background-color: rgba(52, 211, 153, 0.15);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.3);
    }
    .status-alert {
        background-color: rgba(248, 113, 113, 0.15);
        color: #F87171;
        border: 1px solid rgba(248, 113, 113, 0.3);
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0% { opacity: 0.6; }
        50% { opacity: 1; }
        100% { opacity: 0.6; }
    }
    
    /* Text explanation layout styling */
    .explanation-text {
        font-size: 15px;
        line-height: 1.6;
        color: #CBD5E1;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# UTILITY FUNCTIONS FOR CACHED DATA & MODELS
# ==========================================
@st.cache_data
def get_base_data():
    """Loads transaction sequence data and returns dataframe."""
    if not os.path.exists("transactions.csv"):
        # Generate transactions if missing
        df = generate_synthetic_data(num_customers=5000, fraud_rate=0.05)
        df.to_csv("transactions.csv", index=False)
    else:
        df = pd.read_csv("transactions.csv")
    return df

def load_metadata():
    """Loads pre-trained model metadata."""
    if os.path.exists("weights/model_metadata.json"):
        with open("weights/model_metadata.json", "r") as f:
            return json.load(f)
    return None

def load_pytorch_model(model_name, feature_dim):
    """Loads a specific PyTorch model with pre-trained weights."""
    if model_name == "Dense":
        model = DenseModel(seq_len=5, feature_dim=feature_dim)
        path = "weights/dense_model.pt"
    elif model_name == "LSTM":
        model = LSTMModel(feature_dim=feature_dim)
        path = "weights/lstm_model.pt"
    elif model_name == "LSTM_Attention":
        model = LSTMAttentionModel(feature_dim=feature_dim, use_pe=False)
        path = "weights/lstm_attention_model.pt"
    elif model_name == "LSTM_Attention_PE":
        model = LSTMAttentionModel(feature_dim=feature_dim, use_pe=True)
        path = "weights/lstm_attention_pe_model.pt"
    else:
        return None
        
    if os.path.exists(path):
        model.load_state_dict(torch.load(path))
    model.eval()
    return model

# ==========================================
# PAGE HEADER
# ==========================================
st.markdown("""
<div class="header-container">
    <div class="header-title">🛡️ GuardianAI</div>
    <div class="header-subtitle">Deep Learning Fraud Intelligence System &bull; Sequential Financial Transaction Analysis</div>
</div>
""", unsafe_allow_html=True)

# Load base data and metadata
df = get_base_data()
metadata = load_metadata()

if metadata is None:
    st.error("Model weights or metadata not found. Please run the training pipeline first: `python3 models.py`.")
    st.stop()

features_list = metadata['features']
mean = np.array(metadata['mean'])
scale = np.array(metadata['scale'])

# ==========================================
# STREAMLIT TOP-LEVEL NAVIGATION (TABS)
# ==========================================
tab_understanding, tab_eda, tab_models, tab_pe, tab_dashboard, tab_simulation = st.tabs([
    "📈 Business & Data Understanding",
    "📊 Exploratory Data Analysis",
    "🧠 Model Training & Evaluation",
    "🧪 Positional Encoding Experiment",
    "🛡️ Fraud Intelligence Dashboard",
    "⚡ Real-Time Simulator"
])

# ==========================================
# TAB 1: BUSINESS & DATA UNDERSTANDING
# ==========================================
with tab_understanding:
    with st.container(border=True):
        st.markdown('<div class="card-title">Business & Fraud Dynamics</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            ### Why is Fraud Detection Difficult?
            
            Fraud detection presents unique technical and operational challenges compared to standard classification tasks:
            
            1. **Adversarial & Dynamic Nature**: Fraud is a moving target. Fraudsters actively adapt their behavior, tactics, and thresholds to bypass detection rules (known as *Concept Drift*).
            2. **Extreme Class Imbalance**: Real-world fraud rates are typically below 0.1% to 1%. A model trained on unbalanced data is prone to predicting the majority class (legitimate) exclusively.
            3. **Cost Asymmetry**: The cost of a False Negative (missing fraud, resulting in financial loss and regulatory fines) is vastly different from a False Positive (blocking a customer card, causing frustration and attrition).
            4. **Real-time Latency Constraints**: Transactions must be approved or flagged in milliseconds. Models must evaluate complex sequences and patterns almost instantly.
            5. **Fragmented/Sequential Behavior**: Single transactions often look innocent in isolation. The anomaly is visible only when analyzing the *progression* or *velocity* of successive transactions.
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown("""
            ### Why is Accuracy Alone Misleading?
            
            Consider a dataset of **10,000 transactions** where **10 are fraudulent** (0.1% fraud rate):
            
            * A naive, **dummy classifier** that simply predicts *every* transaction is legitimate achieves an **accuracy of 99.9%**.
            * However, this classifier has **0% Recall**—it detects zero fraudulent transactions and prevents zero losses.
            
            Therefore, we must utilize alternative evaluation metrics:
            - **Precision**: Out of all predicted fraud alerts, how many are actually fraud? (Minimizes false alarms).
            - **Recall (Sensitivity)**: Out of all actual fraud cases, how many did the system catch? (Minimizes missed fraud).
            - **F1-Score**: The harmonic mean of Precision and Recall, providing a balanced metric for highly imbalanced classes.
            - **ROC-AUC & PR-AUC**: Measure how well the model discriminates between fraud and legitimate transactions across all threshold options.
            """, unsafe_allow_html=True)
            
    with st.container(border=True):
        st.markdown('<div class="card-title">Sequential Transaction Representation</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="explanation-text">
        In this system, we process transaction data as <b>sequential customer history windows</b>. 
        Rather than treating each transaction as an independent data point, the model evaluates a window of 5 consecutive customer transactions.
        <br><br>
        The first 4 transactions (Txn 1 to Txn 4) establish the customer's behavioral baseline (amounts, category preferences, locations, and time spacing). 
        The network uses this historical context to evaluate the 5th incoming transaction (Txn 5) and output its probability of being fraudulent.
        </div>
        """, unsafe_allow_html=True)
        
        # Visual illustration of sequence
        st.markdown("""
        <div style="display: flex; justify-content: space-around; align-items: center; background: #1E293B; border-radius: 12px; padding: 20px; border: 1px solid rgba(255, 255, 255, 0.05); margin-top: 20px;">
            <div style="text-align: center;">
                <div style="background-color: #334155; padding: 12px 20px; border-radius: 8px; border-top: 4px solid #6366F1;">
                    <b style="color:#FFF;">Txn 1</b><br><span style="color:#94A3B8; font-size:12px;">$35.20 &bull; Gas Station</span>
                </div>
                <span style="font-size:12px; color:#64748B;">T = 0 mins</span>
            </div>
            <div style="font-size: 24px; color: #475569;">&rarr;</div>
            <div style="text-align: center;">
                <div style="background-color: #334155; padding: 12px 20px; border-radius: 8px; border-top: 4px solid #6366F1;">
                    <b style="color:#FFF;">Txn 2</b><br><span style="color:#94A3B8; font-size:12px;">$12.50 &bull; Dining</span>
                </div>
                <span style="font-size:12px; color:#64748B;">T = +320 mins</span>
            </div>
            <div style="font-size: 24px; color: #475569;">&rarr;</div>
            <div style="text-align: center;">
                <div style="background-color: #334155; padding: 12px 20px; border-radius: 8px; border-top: 4px solid #6366F1;">
                    <b style="color:#FFF;">Txn 3</b><br><span style="color:#94A3B8; font-size:12px;">$42.00 &bull; Groceries</span>
                </div>
                <span style="font-size:12px; color:#64748B;">T = +1440 mins</span>
            </div>
            <div style="font-size: 24px; color: #475569;">&rarr;</div>
            <div style="text-align: center;">
                <div style="background-color: #334155; padding: 12px 20px; border-radius: 8px; border-top: 4px solid #6366F1;">
                    <b style="color:#FFF;">Txn 4</b><br><span style="color:#94A3B8; font-size:12px;">$25.10 &bull; Dining</span>
                </div>
                <span style="font-size:12px; color:#64748B;">T = +1880 mins</span>
            </div>
            <div style="font-size: 24px; color: #6366F1; font-weight: bold;">&rarr; (Evaluating) &rarr;</div>
            <div style="text-align: center;">
                <div style="background-color: #451A1A; padding: 12px 20px; border-radius: 8px; border: 1px solid #EF4444; border-top: 4px solid #EF4444;">
                    <b style="color:#FFF;">Candidate Txn 5</b><br><span style="color:#FCA5A5; font-size:12px;">$1,850 &bull; Cash Out</span>
                </div>
                <span style="font-size:12px; color:#EF4444; font-weight: bold;">T = +1881 mins (Velocity Violation)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# TAB 2: EXPLORATORY DATA ANALYSIS
# ==========================================
with tab_eda:
    with st.container(border=True):
        st.markdown('<div class="card-title">Class Imbalance & Sequence Distribution Statistics</div>', unsafe_allow_html=True)
        
        # Extract stats from sequence endpoints
        txn5_df = df[df['txn_seq'] == 5]
        total_sequences = len(txn5_df)
        fraud_sequences = int(txn5_df['is_fraud'].sum())
        legit_sequences = total_sequences - fraud_sequences
        
        fraud_pct = (fraud_sequences / total_sequences) * 100
        legit_pct = (legit_sequences / total_sequences) * 100
        imbalance_ratio = legit_sequences / fraud_sequences if fraud_sequences > 0 else 0
        
        # Custom HTML KPI Grid
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <div class="kpi-label">Total Customer Sequences</div>
                <div class="kpi-value cyan">{total_sequences:,}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Legitimate Sequences</div>
                <div class="kpi-value green">{legit_sequences:,} ({legit_pct:.1f}%)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Fraudulent Sequences</div>
                <div class="kpi-value rose">{fraud_sequences:,} ({fraud_pct:.1f}%)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Class Imbalance Ratio</div>
                <div class="kpi-value indigo">{imbalance_ratio:.1f} : 1</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    col1, col2 = st.columns(2)
    
    with col1:
        with st.container(border=True):
            st.markdown('<div class="card-title">Transaction Amount Distribution</div>', unsafe_allow_html=True)
            
            log_scale = st.checkbox("Apply Logarithmic (Log-10) Scale for Amount", value=True)
            
            fig_dist = go.Figure()
            
            # Legitimate Amounts
            legit_amounts = df[df['is_fraud'] == 0]['amount']
            fraud_amounts = df[df['is_fraud'] == 1]['amount']
            
            if log_scale:
                legit_vals = np.log10(legit_amounts + 1)
                fraud_vals = np.log10(fraud_amounts + 1)
                xaxis_title = "Log10(Transaction Amount + $1)"
            else:
                legit_vals = legit_amounts
                fraud_vals = fraud_amounts
                xaxis_title = "Transaction Amount ($)"
                
            fig_dist.add_trace(go.Histogram(
                x=legit_vals,
                name="Legitimate Transactions",
                marker_color="#34D399",
                opacity=0.6,
                nbinsx=50
            ))
            fig_dist.add_trace(go.Histogram(
                x=fraud_vals,
                name="Fraudulent Transactions",
                marker_color="#F87171",
                opacity=0.7,
                nbinsx=50
            ))
            
            fig_dist.update_layout(
                barmode='overlay',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                xaxis=dict(title=xaxis_title, gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(title="Count", gridcolor='rgba(255,255,255,0.05)'),
                margin=dict(l=40, r=40, t=10, b=40),
                legend=dict(x=0.7, y=0.9, bgcolor='rgba(17,24,39,0.8)')
            )
            
            st.plotly_chart(fig_dist, use_container_width=True)
            
    with col2:
        with st.container(border=True):
            st.markdown('<div class="card-title">Correlation Heatmap of Transaction Features</div>', unsafe_allow_html=True)
            
            # Compute correlation on base feature columns
            corr_cols = ['amount', 'time_delta_mins', 'distance_miles', 'hour_of_day', 'day_of_week', 'category', 'is_fraud']
            corr_matrix = df[corr_cols].corr()
            
            # Render Heatmap
            fig_corr = px.imshow(
                corr_matrix,
                labels=dict(x="Feature", y="Feature", color="Correlation"),
                x=['Amount', 'Time Delta', 'Distance', 'Hour', 'Day', 'Category', 'Is Fraud'],
                y=['Amount', 'Time Delta', 'Distance', 'Hour', 'Day', 'Category', 'Is Fraud'],
                color_continuous_scale="RdBu",
                zmin=-1,
                zmax=1,
                text_auto=".2f"
            )
            
            fig_corr.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                margin=dict(l=40, r=40, t=10, b=40),
                coloraxis_colorbar=dict(title="Corr")
            )
            
            st.plotly_chart(fig_corr, use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="card-title">Transaction Profile Comparisons</div>', unsafe_allow_html=True)
        
        col_box1, col_box2 = st.columns(2)
        with col_box1:
            # Distance comparison Box Plot
            fig_box_dist = px.box(
                df,
                x="is_fraud",
                y="distance_miles",
                color="is_fraud",
                color_discrete_map={0: "#34D399", 1: "#F87171"},
                category_orders={"is_fraud": [0, 1]},
                labels={"is_fraud": "Is Fraud", "distance_miles": "Distance from Home (miles)"},
                title="Geographical Distance from Home: Fraud vs. Non-Fraud"
            )
            fig_box_dist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                showlegend=False,
                xaxis=dict(tickvals=[0, 1], ticktext=["Legit", "Fraud"], gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)', type="log") # log scale due to heavy tail
            )
            st.plotly_chart(fig_box_dist, use_container_width=True)
            
        with col_box2:
            # Category breakdown for normal vs fraud
            cat_counts = df.groupby(['is_fraud', 'category']).size().reset_index(name='count')
            cat_counts['category_name'] = cat_counts['category'].map(CAT_MAP)
            
            # Calculate percentages inside groups
            group_sums = cat_counts.groupby('is_fraud')['count'].transform('sum')
            cat_counts['percentage'] = (cat_counts['count'] / group_sums) * 100
            
            # Map class to string labels for proper legend naming
            cat_counts['Transaction Class'] = cat_counts['is_fraud'].map({0: "Legitimate", 1: "Fraudulent"})
            
            fig_bar_cat = px.bar(
                cat_counts,
                x="category_name",
                y="percentage",
                color="Transaction Class",
                barmode="group",
                color_discrete_map={"Legitimate": "#34D399", "Fraudulent": "#F87171"},
                labels={"category_name": "Category", "percentage": "Percentage of Transactions (%)"},
                title="Transaction Category Distribution: Fraud vs. Non-Fraud"
            )
            fig_bar_cat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                legend=dict(bgcolor='rgba(17,24,39,0.8)'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_bar_cat, use_container_width=True)

# ==========================================
# TAB 3: MODEL TRAINING & COMPARISON
# ==========================================
with tab_models:
    with st.container(border=True):
        st.markdown('<div class="card-title">Deep Learning Model Architectures</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="explanation-text">
        We compare three deep learning structures to predict fraud:
        <ol>
            <li><b>Model A: Dense Baseline Network</b>: Flattens the $5 \times 11$ input sequence dimensions into a single $55$-dimensional feature vector, processing it via fully connected layers. This ignores time step boundaries.</li>
            <li><b>Model B: LSTM (Long Short-Term Memory)</b>: Processes the 5 transaction vectors sequentially. The output of the final time-step (Txn 5) represents the condensed memory context of the sequence, feeding a Sigmoid output node.</li>
            <li><b>Model C: LSTM + Attention</b>: Instead of relying purely on the final hidden state, this model uses a self-attention mechanism to query all 5 hidden states. It constructs a weighted average vector based on alignment relevance, exposing what parts of the history triggered the fraud alert.</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)
        
    with st.container(border=True):
        st.markdown('<div class="card-title">Comparative Performance Metrics</div>', unsafe_allow_html=True)
        
        # Retrieve performance from JSON
        m = metadata['metrics']
        comp_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            "Model A (Dense)": [m['Dense']['accuracy'], m['Dense']['precision'], m['Dense']['recall'], m['Dense']['f1'], m['Dense']['roc_auc']],
            "Model B (LSTM)": [m['LSTM']['accuracy'], m['LSTM']['precision'], m['LSTM']['recall'], m['LSTM']['f1'], m['LSTM']['roc_auc']],
            "Model C (LSTM + Attn)": [m['LSTM_Attention']['accuracy'], m['LSTM_Attention']['precision'], m['LSTM_Attention']['recall'], m['LSTM_Attention']['f1'], m['LSTM_Attention']['roc_auc']]
        })
        
        # Render table nicely
        st.dataframe(comp_df.style.format(precision=4).background_gradient(cmap="Blues", subset=["Model A (Dense)", "Model B (LSTM)", "Model C (LSTM + Attn)"]), use_container_width=True)
        
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            # Plot F1-Score comparison
            fig_f1 = go.Figure()
            fig_f1.add_trace(go.Bar(
                x=["Model A (Dense)", "Model B (LSTM)", "Model C (LSTM+Attn)"],
                y=[m['Dense']['f1'], m['LSTM']['f1'], m['LSTM_Attention']['f1']],
                marker_color=["#475569", "#6366F1", "#10B981"],
                text=[f"{m['Dense']['f1']:.4f}", f"{m['LSTM']['f1']:.4f}", f"{m['LSTM_Attention']['f1']:.4f}"],
                textposition='auto',
            ))
            fig_f1.update_layout(
                title="F1-Score Comparison (Higher is Better)",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                yaxis=dict(range=[0, 1.05], gridcolor='rgba(255,255,255,0.05)'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                margin=dict(l=40, r=40, t=40, b=40)
            )
            st.plotly_chart(fig_f1, use_container_width=True)
            
        with col_t2:
            # Plot ROC-AUC comparison
            fig_auc = go.Figure()
            fig_auc.add_trace(go.Bar(
                x=["Model A (Dense)", "Model B (LSTM)", "Model C (LSTM+Attn)"],
                y=[m['Dense']['roc_auc'], m['LSTM']['roc_auc'], m['LSTM_Attention']['roc_auc']],
                marker_color=["#475569", "#6366F1", "#10B981"],
                text=[f"{m['Dense']['roc_auc']:.4f}", f"{m['LSTM']['roc_auc']:.4f}", f"{m['LSTM_Attention']['roc_auc']:.4f}"],
                textposition='auto',
            ))
            fig_auc.update_layout(
                title="ROC-AUC Comparison (Discriminatory Power)",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                yaxis=dict(range=[0.9, 1.01], gridcolor='rgba(255,255,255,0.05)'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                margin=dict(l=40, r=40, t=40, b=40)
            )
            st.plotly_chart(fig_auc, use_container_width=True)
            
    with st.container(border=True):
        st.markdown('<div class="card-title">Training Pipeline Control</div>', unsafe_allow_html=True)
        st.markdown("""
        Want to run the complete training pipeline again with customized parameters? 
        Modify epochs below and click the train trigger.
        """)
        
        epochs_input = st.slider("Select Epochs", min_value=5, max_value=40, value=15)
        
        if st.button("🚀 Re-Train All Deep Learning Models"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Run in separate thread/function
            status_text.text("Splitting datasets & loading tensors...")
            train_ds, val_ds, test_ds, features, mean_new, scale_new = prepare_sequential_datasets(df)
            train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
            
            seq_len = 5
            feature_dim = len(features)
            
            # Models
            model_a = DenseModel(seq_len, feature_dim)
            model_b = LSTMModel(feature_dim)
            model_c = LSTMAttentionModel(feature_dim, use_pe=False)
            model_d = LSTMAttentionModel(feature_dim, use_pe=True)
            
            # We will train step-by-step
            status_text.text("Training Model A: Dense Baseline...")
            hist_a = train_model(model_a, train_loader, val_loader, epochs=epochs_input, is_attn=False)
            progress_bar.progress(25)
            
            status_text.text("Training Model B: LSTM...")
            hist_b = train_model(model_b, train_loader, val_loader, epochs=epochs_input, is_attn=False)
            progress_bar.progress(50)
            
            status_text.text("Training Model C: LSTM + Attention...")
            hist_c = train_model(model_c, train_loader, val_loader, epochs=epochs_input, is_attn=True)
            progress_bar.progress(75)
            
            status_text.text("Training Model D: LSTM + Attention + Positional Encoding...")
            hist_d = train_model(model_d, train_loader, val_loader, epochs=epochs_input, is_attn=True)
            progress_bar.progress(100)
            
            status_text.text("Evaluating performance on test dataset...")
            m_a, _, _ = evaluate_model(model_a, test_loader, is_attn=False)
            m_b, _, _ = evaluate_model(model_b, test_loader, is_attn=False)
            m_c, _, _ = evaluate_model(model_c, test_loader, is_attn=True)
            m_d, _, _ = evaluate_model(model_d, test_loader, is_attn=True)
            
            # Save weights
            os.makedirs("weights", exist_ok=True)
            torch.save(model_a.state_dict(), "weights/dense_model.pt")
            torch.save(model_b.state_dict(), "weights/lstm_model.pt")
            torch.save(model_c.state_dict(), "weights/lstm_attention_model.pt")
            torch.save(model_d.state_dict(), "weights/lstm_attention_pe_model.pt")
            
            # Save updated metadata
            updated_metadata = {
                "features": features,
                "mean": mean_new.tolist(),
                "scale": scale_new.tolist(),
                "metrics": {
                    "Dense": m_a,
                    "LSTM": m_b,
                    "LSTM_Attention": m_c,
                    "LSTM_Attention_PE": m_d
                },
                "histories": {
                    "Dense": hist_a,
                    "LSTM": hist_b,
                    "LSTM_Attention": hist_c,
                    "LSTM_Attention_PE": hist_d
                }
            }
            with open("weights/model_metadata.json", "w") as f:
                json.dump(updated_metadata, f, indent=4)
                
            st.success("Training complete! Model weights and stats successfully re-saved. Reloading page...")
            time.sleep(2)
            st.rerun()

# ==========================================
# TAB 4: POSITIONAL ENCODING EXPERIMENT
# ==========================================
with tab_pe:
    with st.container(border=True):
        st.markdown('<div class="card-title">Positional Encoding Analysis</div>', unsafe_allow_html=True)
        
        col_pe1, col_pe2 = st.columns(2)
        with col_pe1:
            st.markdown("""
            ### Why Transaction Order Matters
            
            In transaction logs, order captures critical behavioral features:
            
            * **Velocity Attacks**: Three successive transactions of $100 within 2 minutes is suspicious. In contrast, three transactions of $100 spread over a week represents normal usage. The relative ordering and intervals indicate behavioral speed.
            * **Contextual Escalation**: Credit card fraud often begins with a micro-transaction ($1.00) to verify card validity, immediately followed by high-ticket purchases ($1500.00). If order is randomized, the causal link between authentication testing and cash depletion is lost.
            * **Temporal Patterns**: Transaction frequencies align with daily routines. A midnight purchase after a series of daytime retail activities represents a sudden shift in behavior.
            
            Without positional information, attention networks behave like a **bag of transactions**, calculating weights purely on feature magnitude rather than placement in sequence.
            """, unsafe_allow_html=True)
            
        with col_pe2:
            st.markdown(r"""
            ### Positional Encoding Implementation
            
            We inject sinusoidal wave shapes (matching Transformer positional systems) to represent transaction sequence step numbers ($t \in [1, 5]$).
            
            For a transaction feature tensor $X$ of size $(SeqLen, FeatDim)$, the position encoder generates a wave tensor $PE$ of matching size and merges them:
            $$X_{encoded} = X + PE$$
            
            Where:
            $$PE_{(t, 2i)} = \sin\left(\frac{t}{10000^{2i/d}}\right)$$
            $$PE_{(t, 2i+1)} = \cos\left(\frac{t}{10000^{2i/d}}\right)$$
            
            This enables our self-attention query layers to recognize both transaction values and their structural position inside the customer sequence.
            """, unsafe_allow_html=True)
            
    with st.container(border=True):
        st.markdown('<div class="card-title">Performance Comparison: With vs. Without Positional Encoding</div>', unsafe_allow_html=True)
        
        m_no_pe = metadata['metrics']['LSTM_Attention']
        m_pe = metadata['metrics']['LSTM_Attention_PE']
        
        pe_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            "LSTM + Attention (No PE)": [m_no_pe['accuracy'], m_no_pe['precision'], m_no_pe['recall'], m_no_pe['f1'], m_no_pe['roc_auc']],
            "LSTM + Attention + PE": [m_pe['accuracy'], m_pe['precision'], m_pe['recall'], m_pe['f1'], m_pe['roc_auc']],
            "Difference": [
                m_pe['accuracy'] - m_no_pe['accuracy'],
                m_pe['precision'] - m_no_pe['precision'],
                m_pe['recall'] - m_no_pe['recall'],
                m_pe['f1'] - m_no_pe['f1'],
                m_pe['roc_auc'] - m_no_pe['roc_auc']
            ]
        })
        
        st.dataframe(pe_df.style.format(precision=4).background_gradient(cmap="coolwarm", subset=["Difference"], vmin=-0.1, vmax=0.1), use_container_width=True)
        
        # Text explanation about why the result behaves this way
        st.info("""
        💡 **Analysis Note:** If the Positional Encoding model achieves slightly lower scores, this is expected in recurrent architectures on short sequences. 
        LSTMs process steps recurrence-by-recurrence, meaning they implicitly track step order. Adding positional embeddings to the features before feeding them to the LSTM adds redundant order signals, which can introduce noise or cause minor overfitting. 
        However, in non-recurrent sequence models like Transformers, Positional Encodings are absolutely mandatory because the attention layer is fully permutation-invariant.
        """)

# ==========================================
# TAB 5: FRAUD INTELLIGENCE DASHBOARD
# ==========================================
with tab_dashboard:
    with st.container(border=True):
        st.markdown('<div class="card-title">Upload Customer Logs & Inspect Predictions</div>', unsafe_allow_html=True)
        
        st.markdown("""
        Upload a custom transaction CSV to run inference. The CSV must contain transaction sequence fields: 
        `customer_id`, `txn_seq` (1-5), `amount`, `time_delta_mins`, `distance_miles`, `hour_of_day`, `day_of_week`, and `category` (0-5).
        """)
        
        uploaded_file = st.file_uploader("Upload Transaction Sequences (CSV)", type="csv")
        
        # If no file uploaded, load a validation sample from transactions.csv
        if uploaded_file is not None:
            user_df = pd.read_csv(uploaded_file)
            st.success("Custom CSV file uploaded successfully!")
        else:
            st.info("💡 Showing pre-loaded validation samples (last 20 customers in transactions.csv) as default demonstration.")
            # Load last 100 sequences of transactions.csv
            total_len = len(df)
            user_df = df.iloc[-150:].copy() # 30 customer sequences (150 rows)
            
        # Standardize data format
        required_cols = ["customer_id", "txn_seq", "amount", "time_delta_mins", "distance_miles", "hour_of_day", "day_of_week", "category"]
        missing = [c for c in required_cols if c not in user_df.columns]
        
        if len(missing) > 0:
            st.error(f"Missing required columns in CSV: {missing}")
        else:
            # Run inference
            # 1. Format sequences
            cust_list = user_df['customer_id'].unique()
            
            # Prepare inputs
            inputs = []
            labels = []
            cust_map = []
            raw_sequences = {} # Keep raw records for visualization
            
            # Sort and clean
            user_df = user_df.sort_values(['customer_id', 'txn_seq'])
            
            for cid in cust_list:
                grp = user_df[user_df['customer_id'] == cid]
                if len(grp) == 5:
                    # Store raw data
                    raw_sequences[cid] = grp.reset_index(drop=True)
                    
                    # Normalize features
                    norm_grp = grp.copy()
                    numeric_cols = ["amount", "time_delta_mins", "distance_miles", "hour_of_day", "day_of_week"]
                    
                    # Apply stored mean/scaler parameters
                    norm_grp[numeric_cols] = (norm_grp[numeric_cols] - mean[:5]) / scale[:5]
                    
                    # Create one-hot manually to match features list
                    seq_vectors = []
                    for idx, row in norm_grp.iterrows():
                        vec = [
                            row["amount"],
                            row["time_delta_mins"],
                            row["distance_miles"],
                            row["hour_of_day"],
                            row["day_of_week"]
                        ]
                        # One-hot category
                        cat_vec = [0.0] * 6
                        cat_val = int(row["category"])
                        if 0 <= cat_val < 6:
                            cat_vec[cat_val] = 1.0
                        vec.extend(cat_vec)
                        seq_vectors.append(vec)
                        
                    inputs.append(seq_vectors)
                    cust_map.append(cid)
                    if 'is_fraud' in grp.columns:
                        labels.append(grp.iloc[-1]['is_fraud'])
                    else:
                        labels.append(0)
                        
            if len(inputs) == 0:
                st.warning("No complete sequence of length 5 found in the uploaded file.")
            else:
                X_tensor = torch.tensor(inputs, dtype=torch.float32)
                
                # Load models for prediction comparison
                model_lstm_attn = load_pytorch_model("LSTM_Attention", len(features_list))
                
                with torch.no_grad():
                    probs, attn_weights = model_lstm_attn(X_tensor)
                    probs = probs.numpy()
                    attn_weights = attn_weights.numpy()
                    
                # Create prediction DataFrame
                pred_records = []
                for i, cid in enumerate(cust_map):
                    final_txn = raw_sequences[cid].iloc[-1]
                    pred_records.append({
                        "Customer ID": cid,
                        "Txn 5 Amount": f"${final_txn['amount']:.2f}",
                        "Category": CAT_MAP[int(final_txn['category'])],
                        "Time Delta (min)": final_txn['time_delta_mins'],
                        "Distance (mi)": final_txn['distance_miles'],
                        "Fraud Prob": probs[i],
                        "Target Label": int(labels[i]) if 'is_fraud' in user_df.columns else "N/A",
                        "Risk Level": "🚨 HIGH RISK" if probs[i] >= 0.70 else ("⚠️ ELEVATED" if probs[i] >= 0.25 else "✅ SAFE")
                    })
                    
                pred_df = pd.DataFrame(pred_records)
                
                # Show overall high-risk stats
                high_risk_count = len(pred_df[pred_df['Fraud Prob'] >= 0.70])
                elevated_count = len(pred_df[(pred_df['Fraud Prob'] >= 0.25) & (pred_df['Fraud Prob'] < 0.70)])
                safe_count = len(pred_df[pred_df['Fraud Prob'] < 0.25])
                
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-card">
                        <div class="kpi-label">Analyzed Customers</div>
                        <div class="kpi-value cyan">{len(pred_df)}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">High Risk Alerts (>=70%)</div>
                        <div class="kpi-value rose">{high_risk_count}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Elevated Risk (25% - 70%)</div>
                        <div class="kpi-value indigo">{elevated_count}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Verified Safe (<25%)</div>
                        <div class="kpi-value green">{safe_count}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Predict table
                st.markdown('<div class="card-title">Customer Risks Summary</div>', unsafe_allow_html=True)
                
                # Style helper
                def color_risk(val):
                    if '🚨' in str(val): return 'color: #F87171; font-weight: bold;'
                    elif '⚠️' in str(val): return 'color: #FBBF24; font-weight: bold;'
                    else: return 'color: #34D399;'
                    
                st.dataframe(
                    pred_df.style.map(color_risk, subset=["Risk Level"])
                    .format({"Fraud Prob": "{:.2%}"}),
                    use_container_width=True
                )
                
    # ==========================================
    # ATTENTION INVESTIGATION SECTION
    # ==========================================
    if 'cust_map' in locals() and len(cust_map) > 0:
        with st.container(border=True):
            st.markdown('<div class="card-title">Attention Investigation - Transaction Weights Analyzer</div>', unsafe_allow_html=True)
            
            selected_cust = st.selectbox("Select Customer Sequence to Trace Attention Weights", cust_map)
            
            if selected_cust:
                cust_idx = cust_map.index(selected_cust)
                weights = attn_weights[cust_idx]
                history_df = raw_sequences[selected_cust]
                prob_val = probs[cust_idx]
                
                st.markdown(f"**Customer Sequence Risk Assessment for {selected_cust}:**")
                
                risk_status_html = ""
                if prob_val >= 0.70:
                    risk_status_html = f'<span class="status-badge status-alert">🚨 FRAUD RISK DETECTED ({prob_val:.1%})</span>'
                else:
                    risk_status_html = f'<span class="status-badge status-safe">✅ SAFE TRANSACTION ({prob_val:.1%})</span>'
                
                st.markdown(f"Status: {risk_status_html}", unsafe_allow_html=True)
                
                # HTML sequence view with styled weights
                st.markdown("##### Sequential Transaction History Window (Txn 1 to Txn 5)")
                
                nodes_html = '<div class="attn-flow-container">'
                for step in range(5):
                    row = history_df.iloc[step]
                    w = weights[step]
                    
                    is_target = "target" if step == 4 else ""
                    cat_name = CAT_MAP[int(row['category'])]
                    badge_color = CAT_COLORS[int(row['category'])]
                    
                    nodes_html += f"""
                    <div class="attn-step-node {is_target}">
                        <div class="attn-step-header">TRANSACTION {step+1}</div>
                        <div class="attn-step-amount">${row['amount']:.2f}</div>
                        <div class="attn-step-badge" style="background-color: {badge_color};">{cat_name}</div>
                        <div style="font-size: 11px; color: #94A3B8; margin-top: 5px;">
                            Dist: {row['distance_miles']} mi<br>
                            &Delta;T: {row['time_delta_mins']} min
                        </div>
                        <div class="attn-weight-bar-bg">
                            <div class="attn-weight-bar-fill" style="width: {w*100}%;"></div>
                        </div>
                        <div class="attn-pct-text">{w*100:.1f}% Attn</div>
                    </div>
                    """
                    if step < 4:
                        nodes_html += '<div style="align-self: center; font-size: 24px; color: #475569;">&rarr;</div>'
                nodes_html += '</div>'
                
                st.markdown(nodes_html, unsafe_allow_html=True)
                
                # Plotly Attention weights comparison bar chart
                fig_attn_bar = go.Figure()
                fig_attn_bar.add_trace(go.Bar(
                    x=["Txn 1", "Txn 2", "Txn 3", "Txn 4", "Txn 5 (Candidate)"],
                    y=weights,
                    marker_color=["#475569", "#475569", "#475569", "#475569", "#EF4444"] if prob_val >= 0.70 else ["#6366F1"]*5,
                    text=[f"{w*100:.1f}%" for w in weights],
                    textposition='auto',
                ))
                
                fig_attn_bar.update_layout(
                    title=f"Attention Weights Distribution for {selected_cust}",
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#E2E8F0',
                    yaxis=dict(title="Attention Weight", range=[0, 1.05], gridcolor='rgba(255,255,255,0.05)'),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                    margin=dict(l=40, r=40, t=40, b=40)
                )
                st.plotly_chart(fig_attn_bar, use_container_width=True)
                
                # Explain weight dynamics
                max_attn_idx = np.argmax(weights)
                max_row = history_df.iloc[max_attn_idx]
                
                st.markdown(f"""
                💡 **Attention Reasoning:** The neural network focused most of its attention (**{weights[max_attn_idx]*100:.1f}%**) on **Transaction {max_attn_idx+1}** 
                (Amount: **${max_row['amount']:.2f}**, Category: **{CAT_MAP[int(max_row['category'])]}**, Distance: **{max_row['distance_miles']} mi**, Delta-T: **{max_row['time_delta_mins']} min**).
                This step was recognized as having the highest sequential variance or correlation to the predicted target state, causing the model to weight it heavily when constructing its sequence vector.
                """)

# ==========================================
# TAB 6: REAL-TIME TRANSACTION SIMULATOR
# ==========================================
with tab_simulation:
    with st.container(border=True):
        st.markdown('<div class="card-title">Real-Time Fraud Detection Simulation</div>', unsafe_allow_html=True)
        st.markdown("""
        This simulator demonstrates the real-time processing capability of the sequential LSTM + Attention network.
        Incoming customer transactions stream one by one. The system builds sequence contexts from active customer records,
        submits them to the classifier, and triggers alerts when threat thresholds are exceeded.
        """)
        
        col_sim_ctrl, col_sim_stats = st.columns([1, 2])
        
        with col_sim_ctrl:
            st.markdown("**Control Panel**")
            sim_speed = st.slider("Simulation Tick Rate (seconds)", min_value=0.2, max_value=2.0, value=0.5)
            sim_customers_num = st.slider("Active Customer Pool Size", min_value=3, max_value=15, value=6)
            
            sim_trigger = st.button("⚡ Start Real-time Stream Simulation")
            sim_stop = st.button("🛑 Stop Simulation")
            
        with col_sim_stats:
            st.markdown("**Stream Indicators**")
            sim_status = st.empty()
            sim_stats_metrics = st.empty()
            
        st.markdown("---")
        
        # Placeholders for scrolling logs and plots
        col_log, col_plot = st.columns([3, 2])
        with col_log:
            st.markdown("**Live Transaction Stream Logs**")
            log_placeholder = st.empty()
            
        with col_plot:
            st.markdown("**Risk Score Tracking Chart**")
            plot_placeholder = st.empty()
            
        # Persistent lists for plotting
        if "risk_history" not in st.session_state:
            st.session_state.risk_history = []
        if "time_history" not in st.session_state:
            st.session_state.time_history = []
        if "alert_history" not in st.session_state:
            st.session_state.alert_history = []
            
        # Simulator Loop
        if sim_trigger:
            # Load simulator data
            # We will dynamically generate a stream of transactions representing a active customer set
            cust_ids = [f"CUST_SIM_{1000 + i}" for i in range(sim_customers_num)]
            
            # Initialize customer histories (each starts with 4 normal transactions)
            sim_histories = {}
            for cid in cust_ids:
                hist = []
                base_amt = np.random.exponential(scale=35.0) + 5.0
                for i in range(1, 5):
                    hist.append({
                        "customer_id": cid,
                        "txn_seq": i,
                        "amount": round(float(np.random.normal(loc=base_amt, scale=base_amt * 0.25)), 2),
                        "time_delta_mins": round(float(np.random.exponential(scale=700.0)), 1) if i > 1 else 0.0,
                        "distance_miles": round(float(np.random.exponential(scale=5.0)), 2),
                        "hour_of_day": np.random.randint(0, 24),
                        "day_of_week": np.random.randint(0, 7),
                        "category": np.random.choice([0, 1, 2, 3])
                    })
                sim_histories[cid] = hist
                
            # Clear previous histories
            st.session_state.risk_history = []
            st.session_state.time_history = []
            st.session_state.alert_history = []
            
            model = load_pytorch_model("LSTM_Attention", len(features_list))
            
            log_records = []
            txn_count = 0
            fraud_alerts_triggered = 0
            
            sim_status.markdown('<span class="status-badge status-alert">🟢 Simulator Active</span>', unsafe_allow_html=True)
            
            tick = 0
            while True:
                tick += 1
                # 1. Randomly pick a customer
                active_cid = np.random.choice(cust_ids)
                history = sim_histories[active_cid]
                
                # 2. Generate the 5th transaction (randomly legitimate or fraudulent)
                is_fraud_event = (np.random.rand() < 0.20) # 20% fraud frequency for simulation excitation
                
                base_amt = np.mean([t['amount'] for t in history])
                
                if is_fraud_event:
                    fraud_pattern = np.random.choice(["large", "velocity", "distance"])
                    if fraud_pattern == "large":
                        amt = base_amt * np.random.uniform(15.0, 30.0)
                        dt = round(float(np.random.exponential(scale=500.0)), 1)
                        dist = round(float(np.random.exponential(scale=10.0)), 2)
                        cat = np.random.choice([4, 5]) # cash withdrawal or online gaming
                    elif fraud_pattern == "velocity":
                        amt = base_amt * 1.2
                        dt = np.random.uniform(0.1, 3.0) # successive in minutes
                        dist = np.random.uniform(15.0, 40.0)
                        cat = 5 # online gaming
                    else:
                        amt = base_amt
                        dt = np.random.uniform(5.0, 30.0)
                        dist = np.random.uniform(400.0, 1500.0) # travel velocity anomaly
                        cat = np.random.choice([0, 1, 2, 3, 4, 5])
                else:
                    amt = float(np.random.normal(loc=base_amt, scale=base_amt * 0.25))
                    amt = max(1.0, amt)
                    dt = float(np.random.exponential(scale=1440.0))
                    dist = float(np.random.exponential(scale=6.0))
                    cat = np.random.choice([0, 1, 2, 3])
                    
                new_txn = {
                    "customer_id": active_cid,
                    "txn_seq": 5,
                    "amount": round(amt, 2),
                    "time_delta_mins": round(dt, 1),
                    "distance_miles": round(dist, 2),
                    "hour_of_day": np.random.randint(0, 24),
                    "day_of_week": np.random.randint(0, 7),
                    "category": int(cat)
                }
                
                # Assemble full sequence of 5 transactions
                full_seq = history + [new_txn]
                
                # Normalize and format vector
                seq_vectors = []
                for item in full_seq:
                    vec = [
                        item["amount"],
                        item["time_delta_mins"],
                        item["distance_miles"],
                        item["hour_of_day"],
                        item["day_of_week"]
                    ]
                    cat_vec = [0.0] * 6
                    cat_val = int(item["category"])
                    if 0 <= cat_val < 6:
                        cat_vec[cat_val] = 1.0
                    vec.extend(cat_vec)
                    seq_vectors.append(vec)
                    
                # Scale features using pre-saved scaling vector
                seq_np = np.array(seq_vectors, dtype=np.float32)
                seq_np[:, :5] = (seq_np[:, :5] - mean[:5]) / scale[:5]
                
                seq_tensor = torch.tensor(seq_np, dtype=torch.float32).unsqueeze(0) # (1, 5, 11)
                
                # Inference
                with torch.no_grad():
                    prob, attn = model(seq_tensor)
                    prob_val = float(prob.numpy()[0])
                    attn_val = attn.numpy()[0]
                    
                # Log event
                txn_count += 1
                timestamp = time.strftime('%H:%M:%S', time.localtime())
                
                # Display risk metrics
                risk_color = "red" if prob_val >= 0.70 else ("yellow" if prob_val >= 0.25 else "green")
                
                if prob_val >= 0.70:
                    fraud_alerts_triggered += 1
                    alert_text = f"<span style='color:#EF4444; font-weight:bold;'>[{timestamp}] 🚨 ALERT: Fraud Detected! Customer: {active_cid} | Amount: ${amt:.2f} | Category: {CAT_MAP[cat]} | Prob: {prob_val:.1%}</span>"
                else:
                    alert_text = f"<span style='color:#10B981;'>[{timestamp}] ✅ Transaction Approved: {active_cid} | Amount: ${amt:.2f} | Category: {CAT_MAP[cat]} | Prob: {prob_val:.1%}</span>"
                    
                log_records.insert(0, alert_text)
                if len(log_records) > 8:
                    log_records.pop()
                    
                # Update logs UI
                log_placeholder.markdown("<br>".join(log_records), unsafe_allow_html=True)
                
                # Save plotting history
                st.session_state.time_history.append(tick)
                st.session_state.risk_history.append(prob_val)
                st.session_state.alert_history.append(1 if prob_val >= 0.70 else 0)
                
                # Keep history bounds
                if len(st.session_state.time_history) > 30:
                    st.session_state.time_history.pop(0)
                    st.session_state.risk_history.pop(0)
                    st.session_state.alert_history.pop(0)
                    
                # Render plot
                fig_trace = go.Figure()
                # Draw decision boundary (70%)
                fig_trace.add_hline(y=0.7, line_dash="dash", line_color="#EF4444", annotation_text="Fraud Alert Limit (70%)", annotation_position="top left")
                
                # Trace probabilities
                fig_trace.add_trace(go.Scatter(
                    x=st.session_state.time_history,
                    y=st.session_state.risk_history,
                    mode='lines+markers',
                    name='Fraud Probability',
                    line=dict(color='#6366F1', width=3),
                    marker=dict(
                        color=['#EF4444' if r >= 0.70 else '#34D399' for r in st.session_state.risk_history],
                        size=10
                    )
                ))
                fig_trace.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#E2E8F0',
                    yaxis=dict(title="Probability Score", range=[-0.05, 1.05], gridcolor='rgba(255,255,255,0.05)'),
                    xaxis=dict(title="Simulated Ticks", gridcolor='rgba(255,255,255,0.05)'),
                    margin=dict(l=40, r=40, t=10, b=40),
                    height=300
                )
                plot_placeholder.plotly_chart(fig_trace, use_container_width=True)
                
                # Display Stream Stats
                sim_stats_metrics.markdown(f"""
                <div style="display: flex; gap: 20px; justify-content: space-around; background: #1E293B; border-radius: 8px; padding: 10px; border: 1px solid rgba(255,255,255,0.05);">
                    <div style="text-align: center;">
                        <div style="font-size: 11px; color:#94A3B8;">SIM TICK COUNT</div>
                        <div style="font-size: 20px; font-weight: bold; color:#38BDF8;">{tick}</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 11px; color:#94A3B8;">TOTAL ALERTS</div>
                        <div style="font-size: 20px; font-weight: bold; color:#F87171;">{fraud_alerts_triggered}</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 11px; color:#94A3B8;">STREAM EFFICIENCY</div>
                        <div style="font-size: 20px; font-weight: bold; color:#34D399;">100%</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Rotate sequence buffer: Shift customer history (drop 1st txn, append current as normal for next sequential simulation)
                # This enables continuous simulation!
                next_hist = history[1:] + [{
                    "customer_id": active_cid,
                    "txn_seq": 4, # Reset sequence placement to act as historical step 4
                    "amount": new_txn["amount"],
                    "time_delta_mins": new_txn["time_delta_mins"],
                    "distance_miles": new_txn["distance_miles"],
                    "hour_of_day": new_txn["hour_of_day"],
                    "day_of_week": new_txn["day_of_week"],
                    "category": new_txn["category"]
                }]
                
                # Adjust sequence order labels (1-4)
                for s_idx, record in enumerate(next_hist):
                    record["txn_seq"] = s_idx + 1
                    
                sim_histories[active_cid] = next_hist
                
                # Wait for next simulation tick
                time.sleep(sim_speed)
                
        else:
            sim_status.markdown('<span class="status-badge status-safe">🔴 Simulator Idle</span>', unsafe_allow_html=True)
            log_placeholder.info("Click 'Start Real-time Stream Simulation' to trigger transaction stream.")
