import streamlit as st
import time

st.set_page_config(layout="wide")

st.title("Live Proctoring AI Dashboard 📊")

st.header("System Status")
st.success("Server connection is nominal.")

st.header("Live Metrics")
st.write("Real-time data will appear here...")

# Placeholder for a live feed
placeholder = st.empty()

while True:
    with placeholder.container():
        st.metric(label="Attention Score", value="98%", delta="0.5%")
        st.metric(label="Distraction Events", value="2")
        st.metric(label="Cognitive Load", value="Medium", delta="-3%")

        st.info(f"Last updated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    time.sleep(5) # Refresh every 5 seconds