# app.py
import os
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta, timezone
from geopy.geocoders import Nominatim
import plotly.express as px
from dotenv import load_dotenv


load_dotenv()  # Loads variables from .env

# -------------------------
# Config / UI
# -------------------------
st.set_page_config(page_title="SkyLens", layout="wide")
st.title("🌦️ SkyLens — Climate Probability Dashboard")

st.markdown(
    "Probabilities for Very Hot / Very Cold / Very Rainy / Very Windy using NASA POWER historical data, "
    "with thresholds meaningful to humans."
)

# Sidebar inputs
st.sidebar.header("Query")
location_input = st.sidebar.text_input("City / Place", "Kuala Lumpur")
start_date = st.sidebar.date_input("Start date", datetime.now(timezone.utc).date() + timedelta(days=1))
days = st.sidebar.slider("Days to check (1–30)", 1, 30, 7)
show_map = st.sidebar.checkbox("Show location map", True)
generate = st.sidebar.button("Get probabilities")

# Thresholds and endpoints
ABS_THRESHOLDS = {
    "Very Hot": 30.0,    # °C
    "Very Cold": 15.0,   # °C
    "Very Rainy": 10.0,  # mm/day
    "Very Windy": 10.0,  # m/s
}
POWER_BASE = "https://power.larc.nasa.gov/api/temporal/daily/point"
OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/forecast"  # free-tier 5-day / 3-hour
OPENWEATHER_KEY = os.getenv("OPENWEATHER_KEY")  # Get your API key

# -------------------------
# Helper functions
# -------------------------
def geocode_place(place):
    geolocator = Nominatim(user_agent="nasa_power_app")
    try:
        loc = geolocator.geocode(place, timeout=10)
    except Exception as e:
        print("Geocode error:", e)
        return None, None
    if loc:
        return float(loc.latitude), float(loc.longitude)
    return None, None

def fetch_power_data(lat, lon, start="19810101", end=None, params=None):
    if end is None:
        end = datetime.now(timezone.utc).strftime("%Y%m%d")
    url = f"{POWER_BASE}?start={start}&end={end}&latitude={lat}&longitude={lon}&parameters={','.join(params)}&community=AG&format=JSON"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    j = resp.json()
    param_data = j.get("properties", {}).get("parameter", {})
    if not param_data:
        return pd.DataFrame()
    first_param = list(param_data.keys())[0]
    dates = sorted(param_data[first_param].keys())
    df = pd.DataFrame({"DATE": pd.to_datetime(dates, format="%Y%m%d")})
    for p in params:
        df[p] = pd.to_numeric([param_data[p].get(d, np.nan) for d in dates], errors="coerce")
    return df

def fetch_openweather_data(lat, lon):
    try:
        params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_KEY, "units": "metric"}
        resp = requests.get(OPENWEATHER_URL, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if "list" not in data:
            return pd.DataFrame()
        records = []
        for item in data["list"]:
            dt = pd.to_datetime(item["dt"], unit="s", utc=True).tz_convert(None)
            temp = item.get("main", {}).get("temp", np.nan)
            wind = item.get("wind", {}).get("speed", np.nan)
            rain = 0.0
            if "rain" in item and isinstance(item["rain"], dict):
                rain = item["rain"].get("3h", 0.0)
            weather_main = item.get("weather", [{}])[0].get("main", None)
            records.append({"DATETIME": dt, "DATE": dt.date(), "TEMP": temp, "WIND": wind, "RAIN": rain, "WEATHER": weather_main})
        df = pd.DataFrame.from_records(records)
        if df.empty:
            return df
        df_daily = df.groupby("DATE").agg({
            "TEMP": "mean",
            "WIND": "mean",
            "RAIN": "sum",
            "WEATHER": lambda x: x.mode().iloc[0] if not x.mode().empty else (x.iloc[0] if len(x) else None)
        }).reset_index()
        return df_daily
    except Exception as e:
        print("OpenWeather fetch error:", e)
        return pd.DataFrame()

def month_mask(df_dates, month):
    return df_dates.dt.month == month

def compute_probabilities(df_hist, month):
    mask = month_mask(df_hist["DATE"], month)
    subset = df_hist.loc[mask]
    n = len(subset)
    if n == 0:
        return {k: np.nan for k in ["Very Hot", "Very Cold", "Very Rainy", "Very Windy", "Avg Temp", "Avg Rain", "Avg Wind"]} | {"n": 0}

    probs = {}
    if "T2M" in subset:
        vals = subset["T2M"].dropna()
        if len(vals) > 0:
            perc_90 = np.percentile(vals, 90)
            perc_10 = np.percentile(vals, 10)
            probs["Very Hot"] = round(100 * (vals > max(ABS_THRESHOLDS["Very Hot"], perc_90)).sum() / len(vals), 1)
            probs["Very Cold"] = round(100 * (vals < min(ABS_THRESHOLDS["Very Cold"], perc_10)).sum() / len(vals), 1)
            probs["Avg Temp"] = vals.mean()
        else:
            probs["Very Hot"] = probs["Very Cold"] = probs["Avg Temp"] = np.nan
    else:
        probs["Very Hot"] = probs["Very Cold"] = probs["Avg Temp"] = np.nan

    if "PRECTOTCORR" in subset:
        vals = subset["PRECTOTCORR"].dropna()
        if len(vals) > 0:
            probs["Very Rainy"] = round(100 * (vals > ABS_THRESHOLDS["Very Rainy"]).sum() / len(vals), 1)
            probs["Avg Rain"] = vals.mean()
        else:
            probs["Very Rainy"] = probs["Avg Rain"] = np.nan
    else:
        probs["Very Rainy"] = probs["Avg Rain"] = np.nan

    wind_col = "WS2M" if "WS2M" in subset else ("WS10M" if "WS10M" in subset else None)
    if wind_col:
        vals = subset[wind_col].dropna()
        if len(vals) > 0:
            probs["Very Windy"] = round(100 * (vals > ABS_THRESHOLDS["Very Windy"]).sum() / len(vals), 1)
            probs["Avg Wind"] = vals.mean()
        else:
            probs["Very Windy"] = probs["Avg Wind"] = np.nan
    else:
        probs["Very Windy"] = probs["Avg Wind"] = np.nan

    probs["n"] = n
    return probs

def choose_main(probs):
    """Updated to combine multiple conditions into 'Partly'."""
    if probs.get("n",0)==0:
        return ("No historical data","⛔")
    
    conditions = []
    emojis_map = {"Very Rainy":"🌧️","Very Hot":"🔴","Very Cold":"🔵","Very Windy":"🌬️"}
    
    # check thresholds
    for cond in ["Very Rainy","Very Hot","Very Cold","Very Windy"]:
        val = probs.get(cond,0)
        if val>0:
            conditions.append(cond)
    
    if not conditions:
        return ("Normal ☀️","☀️")
    
    # If more than one, combine as Partly
    if len(conditions) == 1:
        main = f"{conditions[0]} ({probs.get(conditions[0],0)}%)"
        emoji = emojis_map.get(conditions[0],"")
    else:
        labels = " & ".join(conditions)
        main = f"Partly {labels}"
        emoji = "".join([emojis_map.get(c,"") for c in conditions[:2]])
    
    return main, emoji

def choose_data_source_and_probs(target_date, df_ow, df_hist):
    if df_ow is not None and not df_ow.empty:
        ow_row = df_ow.loc[df_ow["DATE"] == target_date]
        if not ow_row.empty:
            row = ow_row.iloc[0]
            probs = {
                "Very Hot": 100.0 if row["TEMP"] > ABS_THRESHOLDS["Very Hot"] else 0.0,
                "Very Cold": 100.0 if row["TEMP"] < ABS_THRESHOLDS["Very Cold"] else 0.0,
                "Very Rainy": 100.0 if row["RAIN"] > ABS_THRESHOLDS["Very Rainy"] else 0.0,
                "Very Windy": 100.0 if row["WIND"] > ABS_THRESHOLDS["Very Windy"] else 0.0,
                "Avg Temp": row["TEMP"],
                "Avg Rain": row["RAIN"],
                "Avg Wind": row["WIND"],
                "n": 1
            }
            return probs, "OpenWeather"
    probs = compute_probabilities(df_hist, target_date.month)
    return probs, "NASA"

# -------------------------
# Main execution
# -------------------------
if generate:
    st.info("Fetching geolocation and datasets...")
    lat, lon = geocode_place(location_input)
    if lat is None:
        st.error("Location not found")
        st.stop()
    st.write(f"📍 Location: {location_input} → lat {lat:.4f}, lon {lon:.4f}")

    last_year = datetime.now(timezone.utc).year - 1
    power_params = ["T2M", "PRECTOTCORR", "WS2M", "WS10M"]
    try:
        df_hist = fetch_power_data(lat, lon, start="19810101", end=f"{last_year}1231", params=power_params)
    except Exception as e:
        st.error(f"Error fetching NASA POWER data: {e}")
        st.stop()

    try:
        df_ow = fetch_openweather_data(lat, lon)
    except Exception as e:
        df_ow = pd.DataFrame()
        print("OpenWeather fetch exception:", e)

    results = []
    for d in range(days):
        target = start_date + timedelta(days=d)
        probs, source = choose_data_source_and_probs(target, df_ow, df_hist)
        main_label, emoji = choose_main(probs)
        results.append({
            "Date": target,
            "Main Condition": main_label,
            "Emoji": emoji,
            "n_samples": probs.get("n", 0),
            "Very Hot (%)": probs.get("Very Hot", np.nan),
            "Very Cold (%)": probs.get("Very Cold", np.nan),
            "Very Rainy (%)": probs.get("Very Rainy", np.nan),
            "Very Windy (%)": probs.get("Very Windy", np.nan),
            "Avg Temp (°C)": round(probs.get("Avg Temp", np.nan), 1) if not pd.isna(probs.get("Avg Temp", np.nan)) else np.nan,
            "Avg Rain (mm)": round(probs.get("Avg Rain", np.nan), 1) if not pd.isna(probs.get("Avg Rain", np.nan)) else np.nan,
            "Avg Wind (m/s)": round(probs.get("Avg Wind", np.nan), 1) if not pd.isna(probs.get("Avg Wind", np.nan)) else np.nan,
            "Source": source
        })
    df_out = pd.DataFrame(results)

    # Display cards in original **sebaris** layout
    st.subheader("Daily probabilities")
    max_per_row = 7
    for start_i in range(0, len(df_out), max_per_row):
        slice_df = df_out.iloc[start_i:start_i + max_per_row]
        cols = st.columns(len(slice_df))
        for idx, (_, r) in enumerate(slice_df.iterrows()):
            with cols[idx]:
                st.markdown(f"**{r['Date'].strftime('%a, %d %b %Y')}**")
                st.markdown(f"<div style='font-size:28px'>{r['Emoji']} <strong>{r['Main Condition']}</strong></div>", unsafe_allow_html=True)
                st.caption(f"Samples (years) used: {r['n_samples']} • Source: {r['Source']}")
                st.write(f"🌡️ Temp: {r['Avg Temp (°C)']}°C")
                st.write(f"🌧️ Rain: {r['Avg Rain (mm)']} mm • 🌬️ Wind: {r['Avg Wind (m/s)']} m/s")
                st.write(f"Hot: {r['Very Hot (%)']}% • Cold: {r['Very Cold (%)']}%")
                st.write(f"Rainy: {r['Very Rainy (%)']}% • Windy: {r['Very Windy (%)']}%")

    st.subheader("Probability trends")
    df_chart = df_out.melt(id_vars=["Date"], value_vars=["Very Hot (%)", "Very Cold (%)", "Very Rainy (%)", "Very Windy (%)"],
                            var_name="Condition", value_name="Probability")
    fig = px.line(df_chart, x="Date", y="Probability", color="Condition", markers=True,
                title=f"Extreme-Condition Probabilities for {location_input}")
    st.plotly_chart(fig, use_container_width=True)

    csv = df_out.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", data=csv, file_name=f"{location_input}_probabilities.csv", mime="text/csv")

    if show_map:
        st.subheader("Location (map)")
        st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=6)

else:
    st.info("Enter city, start date, days, then click 'Get probabilities'.")
