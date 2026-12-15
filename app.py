import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Flight Delays & Cancellations Explorer",
    layout="wide"
)

st.title("Flight Delays & Cancellations: Operations Explorer")
st.caption(
    "Interactive view of arrival delays (ARRIVAL_DELAY >= 15 mins on completed flights), "
    "cancellations, delay causes, and route/monthly patterns."
)


@st.cache_data
def load_cleaned_data(parquet_path: str) -> pd.DataFrame:
    return pd.read_parquet(parquet_path)


default_path = os.path.join("data", "processed", "flights_cleaned.parquet")
parquet_path = st.sidebar.text_input("Cleaned Parquet Path", value=default_path)

if not os.path.exists(parquet_path):
    st.info(
        f"Cleaned dataset not found at `{parquet_path}`. "
        "Download `flights_cleaned.zip` from the v1.0.0 GitHub Release and extract "
        "`flights_cleaned.parquet` to that path (or run `src/cleaning.py` first) to view live charts."
    )
    st.stop()

df = load_cleaned_data(parquet_path)

airlines = sorted(df["AIRLINE"].dropna().unique().tolist())
selected_airlines = st.sidebar.multiselect("Select Airline(s)", options=airlines, default=airlines)

filtered_df = df[df["AIRLINE"].isin(selected_airlines)] if selected_airlines else df

completed = filtered_df[(filtered_df["CANCELLED"] == 0) & (filtered_df["DIVERTED"] == 0)].copy()
completed["IS_DELAYED"] = (completed["ARRIVAL_DELAY"] >= 15).astype(int)
if "SCHED_DEP_HOUR" not in completed.columns:
    completed["SCHED_DEP_HOUR"] = (completed["SCHEDULED_DEPARTURE"] // 100) % 24

total_sched = len(filtered_df)
total_cancelled = int((filtered_df["CANCELLED"] == 1).sum())
cancel_rate = (total_cancelled / total_sched * 100) if total_sched > 0 else 0.0
delay_rate = (completed["IS_DELAYED"].mean() * 100) if len(completed) > 0 else 0.0
avg_delay = (
    completed.loc[completed["IS_DELAYED"] == 1, "ARRIVAL_DELAY"].mean()
    if (completed["IS_DELAYED"] == 1).sum() > 0
    else 0.0
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Scheduled Flights", f"{total_sched:,}")
col2.metric("Arrival Delay Rate (%)", f"{delay_rate:.2f}%")
col3.metric("Cancellation Rate (%)", f"{cancel_rate:.2f}%")
col4.metric("Avg Delay of Delayed (mins)", f"{avg_delay:.1f}")

st.subheader("1. Delay Rate by Scheduled Departure Hour (0-23)")
hourly = completed.groupby("SCHED_DEP_HOUR")["IS_DELAYED"].mean() * 100
st.bar_chart(hourly)

st.subheader("2. Monthly Delay Rate (%)")
monthly = completed.groupby("MONTH")["IS_DELAYED"].mean() * 100
st.bar_chart(monthly)

st.subheader("3. Delay Cause Share (%) Across Selected Flights")
cause_cols = [
    "LATE_AIRCRAFT_DELAY",
    "AIRLINE_DELAY",
    "AIR_SYSTEM_DELAY",
    "WEATHER_DELAY",
    "SECURITY_DELAY",
]
available_causes = [c for c in cause_cols if c in completed.columns]
if available_causes:
    delayed_only = completed[completed["IS_DELAYED"] == 1]
    cause_sums = delayed_only[available_causes].fillna(0).sum()
    if cause_sums.sum() > 0:
        cause_share = (cause_sums / cause_sums.sum() * 100).round(2)
        st.bar_chart(cause_share)