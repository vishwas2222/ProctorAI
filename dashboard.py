import streamlit as st

st.title("🎓 Online Exam Monitoring Dashboard")

focus = st.metric("Focus Level", "Focused")
devices = st.metric("Devices Detected", "None")

# In real-time, update using threading or API calls
