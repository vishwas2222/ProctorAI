import streamlit as st
import requests
import pandas as pd
import time
import json
import plotly.express as px

st.set_page_config(page_title="Proctoring Dashboard", page_icon="🛡️", layout="wide")

# --- API URLs (MODIFIED) ---
SESSIONS_URL = "http://127.0.0.1:5000/get_sessions/{student_id}"
DATA_URL = "http://127.0.0.1:5000/get_data/{student_id}/{session_id}"
# ✨ MODIFIED to include session_id
REPORT_URL = "http://127.0.0.1:5000/generate_report/{student_id}/{session_id}"

# ... (helper functions are the same)
@st.cache_data(ttl=5)
def get_sessions(student_id):
    try: res = requests.get(SESSIONS_URL.format(student_id=student_id), timeout=5); return res.json()
    except: return []
@st.cache_data(ttl=2)
def fetch_data(student_id, session_id):
    if not session_id: return pd.DataFrame()
    try:
        res = requests.get(DATA_URL.format(student_id=student_id, session_id=session_id), timeout=5); data = res.json()
        if not data: return pd.DataFrame()
        df = pd.DataFrame(data); df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['alerts'] = df['alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        df['metrics'] = df['metrics'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        return df.sort_values(by='timestamp', ascending=False).reset_index(drop=True)
    except: return pd.DataFrame()

# --- Sidebar Controls ---
st.sidebar.title("Controls")
student_id = st.sidebar.selectbox("1. Select Student:", ("student_001", "student_002", "student_003"))
sessions = get_sessions(student_id)
session_id = st.sidebar.selectbox("2. Select Session:", sessions)

st.sidebar.divider()

# ✨ ADDED THE BUTTON BACK
if session_id: # Only show button if a session is selected
    report_url = REPORT_URL.format(student_id=student_id, session_id=session_id)
    st.sidebar.link_button("📄 Download PDF Report", report_url)

if st.sidebar.button("Refresh Sessions"):
    st.cache_data.clear()

# ... (the rest of the dashboard UI is exactly the same)
st.title(f"Proctoring Dashboard 🛡️")
st.markdown(f"**Student:** `{student_id}` | **Session:** `{session_id}`")

df = fetch_data(student_id, session_id)

if df.empty:
    st.warning("No data found for this session.")
else:
    st.subheader("Latest Status")
    latest_event = df.iloc[0]; latest_metrics = latest_event.get('metrics', {})
    col1, col2, col3 = st.columns(3)
    latest_score = latest_event.get('integrity_score', 100)
    delta = 0
    if len(df) > 1: delta = latest_score - df.iloc[1].get('integrity_score', 100)
    col1.metric("Current Integrity Score", f"{latest_score}/100", f"{delta}", delta_color="inverse" if delta < 0 else "off")
    col2.metric("Current Emotion", latest_metrics.get('emotion', 'N/A'))
    col3.metric("Last Update", latest_event['timestamp'].strftime('%H:%M:%S'))
    latest_alerts = latest_event.get('alerts', [])
    if latest_alerts: st.error(f"**Current Alert:** {' | '.join(latest_alerts)}")
    else: st.success("**Status:** All Clear")
    st.divider()
    vcol1, vcol2 = st.columns(2)
    with vcol1:
        st.subheader("Integrity Score Over Time")
        chart_df = df.sort_values(by='timestamp', ascending=True)
        fig = px.line(chart_df, x='timestamp', y='integrity_score', markers=True, range_y=[0, 105])
        st.plotly_chart(fig, use_container_width=True)
    with vcol2:
        st.subheader("Emotion Distribution")
        df['emotion'] = df['metrics'].apply(lambda x: x.get('emotion', 'Unknown'))
        emotion_counts = df['emotion'].value_counts().reset_index()
        fig_pie = px.pie(emotion_counts, names='emotion', values='count')
        st.plotly_chart(fig_pie, use_container_width=True)

time.sleep(2)
st.rerun()