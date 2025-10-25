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
    page_icon="🛡️",
    layout="wide"
)

# =====================================
# 🔹 Helper Function
# =====================================
@st.cache_data(ttl=2)
def fetch_data():
    """Fetch the latest data from the server and return as a DataFrame."""
    try:
        response = requests.get(SERVER_URL, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if not data: return pd.DataFrame()
            
            df = pd.DataFrame(data)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['alerts'] = df['alerts'].apply(json.loads)
            return df.sort_values(by='timestamp', ascending=False).reset_index(drop=True)
        return pd.DataFrame()
    except requests.exceptions.RequestException:
        return pd.DataFrame()

# =====================================
# 🔹 Dashboard UI
# =====================================
st.title("Live Proctoring AI Dashboard 🛡️")

st.sidebar.title("Controls")
student_id = st.sidebar.selectbox("Select Student:", ("student_001", "student_002", "student_003"))

placeholder = st.empty()

while True:
    df = fetch_data()
    
    with placeholder.container():
        if df.empty:
            st.warning("No data received yet. Is the server and client running?")
        else:
            student_df = df[df['student_id'] == student_id].copy()

            if student_df.empty:
                st.info(f"Waiting for data from {student_id}...")
            # ✨ Defensive check: Ensure the column exists before proceeding
            elif 'integrity_score' not in student_df.columns:
                st.error("Data is being received, but the 'integrity_score' is missing. Please restart the server to recreate the database.")
            else:
                st.subheader(f"Live Status: {student_id}")
                latest_event = student_df.iloc[0]
                # ✨ Use .get() for safety. Provides a default value if key is missing.
                latest_score = latest_event.get('integrity_score', 100)
                
                if len(student_df) > 1:
                    previous_score = student_df.iloc[1].get('integrity_score', 100)
                    delta = latest_score - previous_score
                else:
                    delta = 0

                st.metric(
                    label="**Current Integrity Score**",
                    value=f"{latest_score}/100",
                    delta=f"{delta}",
                    delta_color="inverse" if delta < 0 else "off"
                )

                latest_alerts = latest_event.get('alerts', [])
                if latest_alerts:
                    alert_str = " | ".join([f"⚠️ {a}" for a in latest_alerts])
                    st.error(f"**Last Alert:** {alert_str}")
                else:
                    st.success("**Status:** All Clear")

                st.divider()

                st.subheader("Integrity Score Over Time")
                chart_df = student_df.sort_values(by='timestamp', ascending=True)
                
                fig = px.line(
                    chart_df, x='timestamp', y='integrity_score',
                    title='Score Trend', markers=True, range_y=[0, 105]
                )
                fig.update_layout(xaxis_title="Time", yaxis_title="Integrity Score")
                st.plotly_chart(fig, use_container_width=True)
    
    time.sleep(2)