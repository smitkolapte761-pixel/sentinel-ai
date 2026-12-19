"""
SentinelAI - Live Individual Dashboard
Real-time failure prediction using the TRAINED CNN-LSTM model.
Run: streamlit run live_dashboard.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime

from ai_engine.predictor import FailurePredictor, FailureType
from ai_engine.anomaly_detector import AnomalyDetector
from healing.remediation import HealingEngine
from ml_models.trained_predictor import TrainedPredictor

st.set_page_config(page_title="SentinelAI - Live", page_icon="🛡️", layout="wide")

# ===== LOAD TRAINED MODELS ONCE =====
@st.cache_resource
def load_models():
    pred = TrainedPredictor()
    return pred

@st.cache_resource
def load_components():
    return FailurePredictor(), AnomalyDetector(), HealingEngine()

ml_predictor = load_models()
stat_predictor, anomaly_detector, healing_engine = load_components()

# ===== HEADER =====
st.markdown("# 🛡️ SentinelAI — Live Self-Healing Dashboard")
st.markdown(f"**Model Status:** {'✅ Trained CNN-LSTM Loaded (68,645 params)' if ml_predictor.is_loaded else '❌ No trained model'}")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Model", "CNN-LSTM")
with col2:
    acc = ml_predictor.metadata['results']['cnn_lstm']['test_acc'] * 100 if ml_predictor.metadata else 0
    st.metric("Test Accuracy", f"{acc:.2f}%")
with col3:
    st.metric("Training Samples", "13,000")
with col4:
    st.metric("Sequence Length", "60 steps (15 min)")

st.divider()

# ===== MODE SELECTION =====
mode = st.radio("Select Mode:", ["Manual Metric Input", "Auto Live Monitoring"], horizontal=True)

# ===== INITIALIZE SESSION STATE =====
if 'history' not in st.session_state:
    st.session_state.history = []
if 'healing_log' not in st.session_state:
    st.session_state.healing_log = []

# ===== MODE 1: MANUAL =====
if mode == "Manual Metric Input":
    st.markdown("### Enter Current System Metrics")
    col1, col2, col3 = st.columns(3)
    with col1:
        cpu = st.slider("CPU Usage (%)", 0, 100, 45)
        disk = st.slider("Disk Usage (%)", 0, 100, 58)
    with col2:
        memory = st.slider("Memory Usage (%)", 0, 100, 65)
        network = st.slider("Network Usage (%)", 0, 100, 35)
    with col3:
        rps = st.slider("Requests/sec", 0, 5000, 500)
        err = st.slider("Error Rate (%)", 0.0, 100.0, 1.0)

    if st.button("🔮 Run AI Prediction", type="primary"):
        current = {'cpu': cpu, 'memory': memory, 'disk': disk,
                   'network': network, 'requests_per_second': rps, 'error_rate': err}
        st.session_state.history.append(current)

        # Build sequence for ML model (pad with current value)
        seq_len = ml_predictor.seq_len
        n_feat = ml_predictor.n_feat
        seq = np.tile([cpu/100, memory/100, disk/100, network/100,
                       rps/5000, err/100], (seq_len, 1))

        # ML prediction
        result = ml_predictor.predict(seq)

        st.markdown("### 🤖 CNN-LSTM Model Prediction")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Predicted State", result['failure_type'].upper())
        with col2:
            st.metric("Confidence", f"{result['confidence']*100:.1f}%")
        with col3:
            st.metric("Method", result['method'])

        # Probability bar chart
        probs = result['probabilities']
        fig = go.Figure(go.Bar(
            x=list(probs.keys()),
            y=[p*100 for p in probs.values()],
            marker_color=['#2ecc71' if k == result['failure_type'] else '#95a5a6' for k in probs.keys()]
        ))
        fig.update_layout(title="Model Confidence per Class", yaxis_title="Probability (%)", height=350)
        st.plotly_chart(fig, use_container_width=True)

        # Show individual model votes
        st.markdown("#### 🗳️ Ensemble Votes")
        for mp in result.get('model_predictions', []):
            st.info(f"Model vote: **{mp}**")

        # Healing recommendation
        if result['failure_type'] != 'normal' and result['confidence'] > 0.7:
            st.error(f"⚠️ FAILURE PREDICTED: {result['failure_type']} — Triggering auto-healing!")
            pred_obj = type('P', (), {})()
            pred_obj.failure_type = FailureType.MEMORY_EXHAUSTION if 'memory' in result['failure_type'] else FailureType.CPU_OVERLOAD
            pred_obj.confidence = result['confidence']
            results = healing_engine.execute_healing(pred_obj)
            for r in results:
                icon = "✅" if r.success else "❌"
                st.warning(f"{icon} **{r.action.value}** — {r.message}")
        else:
            st.success("✅ System Normal — No healing needed")

# ===== MODE 2: LIVE MONITORING =====
else:
    st.markdown("### 🔴 Live Monitoring Stream")
    col1, col2 = st.columns([1, 3])
    with col1:
        scenario = st.selectbox("Failure Scenario", ["normal", "cpu_spike", "memory_leak", "disk_fill", "network_surge"])
        run = st.toggle("Start Monitoring")
    with col2:
        if scenario != "normal":
            st.warning(f"⚠️ Injecting **{scenario}** failure pattern into the metric stream")

    if run:
        ph1, ph2 = st.empty(), st.empty()
        chart = st.empty()

        for i in range(60):
            # Generate scenario metrics
            t = i / 10
            if scenario == "normal":
                m = {'cpu': 40+5*np.sin(t), 'memory': 60+3*np.sin(t), 'disk': 55, 'network': 30+4*np.cos(t)}
            elif scenario == "cpu_spike":
                m = {'cpu': min(100, 50 + i*1.5), 'memory': 60, 'disk': 55, 'network': 30}
            elif scenario == "memory_leak":
                m = {'cpu': 45, 'memory': min(100, 55 + i*0.9), 'disk': 55, 'network': 30}
            elif scenario == "disk_fill":
                m = {'cpu': 40, 'memory': 60, 'disk': min(100, 50 + i*0.8), 'network': 30}
            else:
                m = {'cpu': 40, 'memory': 60, 'disk': 55, 'network': min(100, 25 + i*1.3)}

            m.update({'requests_per_second': 500 + 100*np.sin(t), 'error_rate': 1 + (i if scenario != 'normal' else 0)*0.1})

            st.session_state.history.append(m)
            st.session_state.history = st.session_state.history[-100:]

            # ML prediction on real sequence
            seq_len = ml_predictor.seq_len
            seq = np.zeros((seq_len, 6))
            recent = st.session_state.history[-seq_len:]
            keys = ['cpu', 'memory', 'disk', 'network', 'requests_per_second', 'error_rate']
            for j, h in enumerate(recent):
                for k, key in enumerate(keys):
                    seq[j, k] = h[key] / (100 if key in ['cpu','memory','disk','network'] else (5000 if key=='requests_per_second' else 100))

            result = ml_predictor.predict(seq)

            with ph1.container():
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("CPU", f"{m['cpu']:.0f}%")
                c2.metric("Memory", f"{m['memory']:.0f}%")
                c3.metric("Disk", f"{m['disk']:.0f}%")
                c4.metric("Network", f"{m['network']:.0f}%")

            with ph2.container():
                if result['failure_type'] == 'normal':
                    st.success(f"✅ NORMAL — Confidence {result['confidence']*100:.1f}%")
                else:
                    st.error(f"🚨 {result['failure_type'].upper()} detected — Confidence {result['confidence']*100:.1f}%")

            # Rolling chart
            df = pd.DataFrame(st.session_state.history[-40:])
            fig = make_subplots(rows=2, cols=2, subplot_titles=("CPU %","Memory %","Disk %","Network %"))
            fig.add_trace(go.Scatter(y=df['cpu'], name='CPU', line=dict(color='#e74c3c')), row=1, col=1)
            fig.add_trace(go.Scatter(y=df['memory'], name='Mem', line=dict(color='#f39c12')), row=1, col=2)
            fig.add_trace(go.Scatter(y=df['disk'], name='Disk', line=dict(color='#3498db')), row=1, col=1)
            fig.add_trace(go.Scatter(y=df['disk'], name='Disk', line=dict(color='#3498db')), row=2, col=1)
            fig.add_trace(go.Scatter(y=df['network'], name='Net', line=dict(color='#2ecc71')), row=2, col=2)
            fig.update_layout(height=450, showlegend=False, margin=dict(l=20,r=20,t=30,b=20))
            chart.plotly_chart(fig, use_container_width=True)

            time.sleep(0.5)
