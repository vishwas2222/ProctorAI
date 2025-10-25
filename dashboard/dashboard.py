import streamlit as st
import requests
import pandas as pd
import time
import json
import plotly.express as px

# =====================================
# 🔹 Configuration
# =====================================
SERVER_URL = "http://127.0.0.1:5000/get_latest_data"

st.set_page_config(
    page_title="Live Proctoring AI Dashboard",
    page_icon="🧠",
    layout="wide"
)

# =====================================
# 🔹 Helper Function
# =====================================
@st.cache_data(ttl=2) # This cache is the key to our auto-refresh
def fetch_data():
    """Fetch the latest data from the server and return as a DataFrame."""
    try:
        response = requests.get(SERVER_URL, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if not data: return pd.DataFrame()

            df = pd.DataFrame(data)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            # Safely parse JSON strings
            df['alerts'] = df['alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
            df['metrics'] = df['metrics'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
            return df.sort_values(by='timestamp', ascending=False).reset_index(drop=True)
        return pd.DataFrame()
    except requests.exceptions.RequestException:
        return pd.DataFrame()

# =====================================
# 🔹 Dashboard UI (No more while loop)
# =====================================
st.title("Live Proctoring AI Dashboard 🧠")

st.sidebar.title("Controls")
student_id = st.sidebar.selectbox("Select Student:", ("student_001", "student_002", "student_003"))

# ✨ NEW DOWNLOAD BUTTON
st.sidebar.divider()
report_url = f"http://127.0.0.1:5000/generate_report/{student_id}"
st.sidebar.link_button("📄 Download PDF Report", report_url)

# Fetch the data once per run
df = fetch_data()

if df.empty:
    st.warning("No data received yet. Is the server and client running?")
else:
    student_df = df[df['student_id'] == student_id].copy()

    if student_df.empty:
        st.info(f"Waiting for data from {student_id}...")
    elif 'integrity_score' not in student_df.columns:
        st.error("Data is being received, but 'integrity_score' is missing. Please restart the server to recreate the database.")
    else:
        # --- LIVE STATUS ROW ---
        st.subheader(f"Live Status: {student_id}")
        latest_event = student_df.iloc[0]
        latest_metrics = latest_event.get('metrics', {})

        col1, col2, col3 = st.columns(3)

        # Integrity Score Metric
        latest_score = latest_event.get('integrity_score', 100)
        delta = 0
        if len(student_df) > 1:
            previous_score = student_df.iloc[1].get('integrity_score', 100)
            delta = latest_score - previous_score
        col1.metric("Current Integrity Score", f"{latest_score}/100", f"{delta}", delta_color="inverse" if delta < 0 else "off")

        # Emotion Metric
        col2.metric("Current Emotion", latest_metrics.get('emotion', 'N/A'))

        # Last Update Metric
        col3.metric("Last Update", latest_event['timestamp'].strftime('%H:%M:%S'))

        # Alerts display
        latest_alerts = latest_event.get('alerts', [])
        if latest_alerts:
            st.error(f"**Current Alert:** {' | '.join(latest_alerts)}")
        else:
            st.success("**Status:** All Clear")

        st.divider()

        # --- VISUALIZATIONS ROW ---
        vcol1, vcol2 = st.columns(2)

        with vcol1:
            st.subheader("Integrity Score Over Time")
            chart_df = student_df.sort_values(by='timestamp', ascending=True)
            fig = px.line(chart_df, x='timestamp', y='integrity_score', title='Score Trend', markers=True, range_y=[0, 105])
            fig.update_layout(xaxis_title="Time", yaxis_title="Integrity Score")
            st.plotly_chart(fig, use_container_width=True) # No key needed now

        with vcol2:
            st.subheader("Emotion Distribution")
            student_df['emotion'] = student_df['metrics'].apply(lambda x: x.get('emotion', 'Unknown'))
            emotion_counts = student_df['emotion'].value_counts().reset_index()
            emotion_counts.columns = ['emotion', 'count']
            fig_pie = px.pie(emotion_counts, names='emotion', values='count', title='Session Emotion Analysis')
            st.plotly_chart(fig_pie, use_container_width=True) # No key needed now

# --- ✨ New Auto-Refresh Logic ---
time.sleep(2)
st.rerun()
