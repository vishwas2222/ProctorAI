import streamlit as st
import requests
import pandas as pd
import time
import json
from datetime import datetime

# =====================================
# 🔹 Configuration
# =====================================
SERVER_URL = "http://127.0.0.1:5000/get_latest_data"

st.set_page_config(
    page_title="Live Proctoring AI Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# 🔹 Helper Function
# =====================================
def fetch_data():
    """Fetch the latest data from the server and return as a DataFrame."""
    try:
        response = requests.get(SERVER_URL, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if not data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            # Convert timestamp strings to datetime objects for sorting and display
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            # Parse the JSON strings in 'alerts' and 'metrics' columns
            df['alerts'] = df['alerts'].apply(json.loads)
            df['metrics'] = df['metrics'].apply(json.loads)
            return df.sort_values(by='timestamp', ascending=False).reset_index(drop=True)
        else:
            return pd.DataFrame()
    except requests.exceptions.RequestException:
        return pd.DataFrame()

# =====================================
# 🔹 Dashboard UI
# =====================================
st.title("Live Proctoring AI Dashboard 📊")

# --- Sidebar for student selection ---
st.sidebar.title("Controls")
# In a real app, you would fetch a list of students. We'll use a placeholder.
student_id = st.sidebar.selectbox(
    "Select Student:",
    ("student_001", "student_002", "student_003"),
    key="student_selector"
)

# --- Main content area ---
placeholder = st.empty()

while True:
    df = fetch_data()
    
    with placeholder.container():
        if df.empty:
            st.warning(f"No data received for {student_id}. Is the client application running?")
        else:
            # Filter data for the selected student
            student_df = df[df['student_id'] == student_id].copy()

            if student_df.empty:
                st.info(f"Waiting for data from {student_id}...")
            else:
                # --- LATEST STATUS ---
                st.subheader(f"Latest Status for {student_id}")
                latest_event = student_df.iloc[0]
                
                # Use columns for a cleaner layout
                col1, col2, col3, col4 = st.columns(4)
                
                # Display latest metrics
                latest_metrics = latest_event['metrics']
                col1.metric("Face Count", latest_metrics.get('count', 'N/A'))
                col2.metric("Total Blinks", latest_metrics.get('total_blinks', 'N/A'))
                col3.metric("Gaze Velocity", f"{latest_metrics.get('eye_velocity', 0):.3f}")
                
                # Display latest timestamp
                latest_time = latest_event['timestamp'].strftime('%H:%M:%S')
                col4.metric("Last Update Time", latest_time)

                # Display current alerts
                latest_alerts = latest_event['alerts']
                if latest_alerts:
                    alert_str = " | ".join([f"⚠️ {a}" for a in latest_alerts])
                    st.error(f"**Current Alerts:** {alert_str}")
                else:
                    st.success("**Status:** All Clear")
                
                st.divider()

                # --- HISTORICAL ALERT LOG ---
                st.subheader("Historical Alert Log")
                
                # Create a log of only the events that had alerts
                alert_log_df = student_df[student_df['alerts'].apply(lambda x: len(x) > 0)].copy()

                if alert_log_df.empty:
                    st.write("No alerts have been triggered for this student yet.")
                else:
                    # Format for display
                    alert_log_df['Time'] = alert_log_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
                    alert_log_df['Alerts Triggered'] = alert_log_df['alerts'].apply(lambda x: ', '.join(x))
                    
                    st.dataframe(
                        alert_log_df[['Time', 'Alerts Triggered']],
                        use_container_width=True,
                        hide_index=True
                    )
    
    time.sleep(2) # Refresh the dashboard every 2 seconds