import streamlit as st, pandas as pd

st.title("Vehicle Traffic Monitoring Dashboard")
df = pd.read_csv("outputs/counts.csv")

c1, c2 = st.columns(2)
c1.metric("Total vehicles", len(df))
c2.metric("Vehicle types", df["type"].nunique())

st.subheader("Count by vehicle type")
st.bar_chart(df["type"].value_counts())

st.subheader("Traffic over time (per 5 seconds)")
df["bucket"] = (df["time_sec"] // 5) * 5
st.line_chart(df.groupby("bucket").size())

st.video("outputs/result_web.mp4")