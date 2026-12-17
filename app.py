"""Bike-Sharing Demand Prediction - Streamlit website.

Run with:  streamlit run app.py
Needs hour.csv (UCI Bike Sharing Dataset) in the same folder.
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = Path(__file__).parent / "hour.csv"
FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday",
            "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
TARGET = "cnt"
SEASONS = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER = {1: "Clear / few clouds", 2: "Mist / cloudy",
           3: "Light snow or rain", 4: "Heavy rain or snow"}
WEEKDAYS = {0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
            4: "Thursday", 5: "Friday", 6: "Saturday"}
TEAL = "#3E6F7C"
GOLD = "#C9A243"

st.set_page_config(page_title="Bike-Sharing Demand Prediction", page_icon="🚲", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"], .stMarkdown, .stMetric, h1, h2, h3, p, label {
    font-family: "Times New Roman", Times, serif !important;
}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg, #1E2A3A 0%, #3E6F7C 100%);
       color: white; padding: 28px 32px; border-radius: 16px; margin-bottom: 18px;}
.hero h1 {color: white; margin: 0; font-size: 2.3rem;}
.hero p {color: #E5E7EB; margin: 6px 0 0 0; font-size: 1.05rem;}
.kpi {background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.12);
      border-radius: 14px; padding: 16px 18px;}
.kpi .label {color: #9CA3AF; font-size: 0.9rem;}
.kpi .value {font-size: 1.9rem; font-weight: 700;}
.result {border-radius: 16px; padding: 22px 26px; color: white; margin-top: 8px;}
.result .big {font-size: 3rem; font-weight: 700; line-height: 1.1;}
.result .sub {font-size: 1.05rem; opacity: 0.95;}
.gap {border-left: 4px solid #C9A243; padding: 10px 14px; margin: 10px 0;
      background: rgba(255,255,255,0.04); border-radius: 8px;}
.step {display: inline-block; border: 2px solid #3E6F7C; border-radius: 12px;
       padding: 10px 14px; margin: 4px; text-align: center; min-width: 130px;}
.step b {display: block; color: #3E6F7C; font-size: 1.1rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["datetime"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("datetime").reset_index(drop=True)


@st.cache_resource
def train_models(df: pd.DataFrame):
    """Time-based split: first 80% of hours for training, last 20% for testing."""
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    }
    results, preds = [], {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        preds[name] = pred
        results.append({
            "Model": name,
            "MAE (bikes/hour)": mean_absolute_error(y_te, pred),
            "RMSE (bikes/hour)": mean_squared_error(y_te, pred) ** 0.5,
        })
    return models, pd.DataFrame(results), test, preds, train["datetime"].iloc[-1], test["datetime"].iloc[0]


if not DATA_PATH.exists():
    st.error("hour.csv not found. Put the UCI Bike Sharing 'hour.csv' file in the same folder as app.py.")
    st.stop()

df = load_data()
models, results_df, test_df, test_preds, train_end, test_start = train_models(df)
rf = models["Random Forest"]
best_row = results_df.loc[results_df["MAE (bikes/hour)"].idxmin()]

err = test_df[["datetime", "hr", "weathersit", TARGET]].copy()
err["predicted"] = test_preds["Random Forest"]
err["abs_error"] = (err[TARGET] - err["predicted"]).abs()
worst_hour = int(err.groupby("hr")["abs_error"].mean().idxmax())

# ---------- Hero and KPIs ----------
st.markdown(f"""
<div class="hero">
  <h1>Bike-Sharing Demand Prediction</h1>
  <p>Predicting hourly bike rentals so operators can rebalance fleets before demand peaks.</p>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
kpis = [
    (k1, "Hourly records", f"{len(df):,}", "UCI Bike Sharing, 2011-2012"),
    (k2, "Best model", best_row["Model"], f"MAE {best_row['MAE (bikes/hour)']:.1f} bikes/hour"),
    (k3, "Test period starts", f"{test_start:%d %b %Y}", "last 20% of hours"),
    (k4, "Hardest hour to predict", f"{worst_hour:02d}:00", "largest average error"),
]
for col, label, value, note in kpis:
    col.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="label">{note}</div></div>',
        unsafe_allow_html=True)

st.write("")
tab_predict, tab_explore, tab_compare, tab_errors = st.tabs(
    ["Predict", "Explore demand", "Model comparison", "Error analysis"])

# ---------- Predict ----------
with tab_predict:
    st.subheader("Predict rentals for one hour")
    st.caption("Research gap 4 (predictions not linked to operator action): each forecast comes with a suggested operator action.")
    c1, c2 = st.columns(2)
    with c1:
        hr = st.slider("Hour of day", 0, 23, 8)
        weekday = st.selectbox("Day of week", list(WEEKDAYS), format_func=WEEKDAYS.get, index=1)
        season = st.selectbox("Season", list(SEASONS), format_func=SEASONS.get, index=0)
        mnth = st.slider("Month", 1, 12, 6)
        yr = st.selectbox("Year", [0, 1], format_func=lambda v: "2011" if v == 0 else "2012", index=1)
    with c2:
        holiday = st.checkbox("Public holiday")
        weathersit = st.selectbox("Weather", list(WEATHER), format_func=WEATHER.get, index=0)
        temp = st.slider("Temperature (normalised, 0-1)", 0.0, 1.0, 0.5)
        hum = st.slider("Humidity (normalised, 0-1)", 0.0, 1.0, 0.6)
        windspeed = st.slider("Wind speed (normalised, 0-1)", 0.0, 1.0, 0.2)

    workingday = int(weekday not in (0, 6) and not holiday)
    row = pd.DataFrame([{
        "season": season, "yr": yr, "mnth": mnth, "hr": hr,
        "holiday": int(holiday), "weekday": weekday, "workingday": workingday,
        "weathersit": weathersit, "temp": temp, "atemp": temp,
        "hum": hum, "windspeed": windspeed}])
    predicted = max(0, int(round(rf.predict(row)[0])))
    typical = int(round(df.loc[df["hr"] == hr, TARGET].mean()))
    if predicted >= 1.2 * typical:
        colour, status = GOLD, "High demand: send extra bikes to busy stations before this hour."
    elif predicted <= 0.8 * typical:
        colour, status = TEAL, "Low demand: a good hour to move bikes back to the depot."
    else:
        colour, status = "#4B5563", "Typical demand for this hour."
    st.markdown(
        f'<div class="result" style="background:{colour};">'
        f'<div class="sub">Predicted bikes rented this hour (Random Forest)</div>'
        f'<div class="big">{predicted:,}</div>'
        f'<div class="sub">Typical for {hr:02d}:00 across the data: {typical:,} bikes. {status}</div>'
        f'</div>', unsafe_allow_html=True)

# ---------- Explore ----------
with tab_explore:
    st.subheader("When do people rent bikes?")
    st.caption("Research gap 2 (errors rarely broken down): demand is shown by hour, weekday and weather, so the error analysis can be read against it.")
    by_hour = df.groupby("hr", as_index=False)[TARGET].mean()
    st.altair_chart(
        alt.Chart(by_hour).mark_line(point=True, color=TEAL).encode(
            x=alt.X("hr:O", title="Hour of day"),
            y=alt.Y(TARGET, title="Average rentals per hour")).properties(height=300),
        width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        by_wd = df.groupby("weekday", as_index=False)[TARGET].mean()
        by_wd["day"] = by_wd["weekday"].map(WEEKDAYS)
        st.altair_chart(
            alt.Chart(by_wd).mark_bar(color=TEAL).encode(
                x=alt.X("day:N", sort=list(WEEKDAYS.values()), title="Day"),
                y=alt.Y(TARGET, title="Average rentals")).properties(height=250),
            width="stretch")
    with c2:
        by_w = df.groupby("weathersit", as_index=False)[TARGET].mean()
        by_w["weather"] = by_w["weathersit"].map(WEATHER)
        st.altair_chart(
            alt.Chart(by_w).mark_bar(color=GOLD).encode(
                x=alt.X("weather:N", sort=list(WEATHER.values()), title="Weather"),
                y=alt.Y(TARGET, title="Average rentals")).properties(height=250),
            width="stretch")

    st.subheader("Hour versus weekday heatmap")
    heat = df.groupby(["weekday", "hr"], as_index=False)[TARGET].mean()
    heat["day"] = heat["weekday"].map(WEEKDAYS)
    st.altair_chart(
        alt.Chart(heat).mark_rect().encode(
            x=alt.X("hr:O", title="Hour of day"),
            y=alt.Y("day:N", sort=list(WEEKDAYS.values()), title=None),
            color=alt.Color(f"{TARGET}:Q", title="Avg rentals", scale=alt.Scale(scheme="blues"))
        ).properties(height=260),
        width="stretch")

# ---------- Model comparison ----------
with tab_compare:
    st.subheader("Three models on the same held-out test period")
    st.caption("Research gap 1 (random splits overstate accuracy): models are tested on the last 20% of hours. Research gap 3 (hard to compare): all three use the same features and test period.")
    st.markdown(
        f'<div class="result" style="background:{TEAL};">'
        f'<div class="sub">Best model on this test period</div>'
        f'<div class="big">{best_row["Model"]}</div>'
        f'<div class="sub">MAE {best_row["MAE (bikes/hour)"]:.1f} bikes/hour, '
        f'RMSE {best_row["RMSE (bikes/hour)"]:.1f} bikes/hour</div></div>',
        unsafe_allow_html=True)
    st.write("")
    st.dataframe(results_df.round(1), hide_index=True, width="stretch")
    st.caption("Lower is better. MAE is the average miss in bikes per hour; RMSE punishes large misses more.")
    st.altair_chart(
        alt.Chart(results_df).mark_bar(color=TEAL).encode(
            x=alt.X("Model:N", sort=None), y=alt.Y("MAE (bikes/hour):Q")).properties(height=250),
        width="stretch")

# ---------- Error analysis ----------
with tab_errors:
    st.subheader("Where does the Random Forest make its largest errors?")
    st.caption("Research gap 2 (errors rarely broken down): errors are shown by hour and by weather, not as one overall score.")
    c1, c2 = st.columns(2)
    with c1:
        by_h = err.groupby("hr", as_index=False)["abs_error"].mean()
        st.altair_chart(
            alt.Chart(by_h).mark_bar(color=GOLD).encode(
                x=alt.X("hr:O", title="Hour of day"),
                y=alt.Y("abs_error:Q", title="Mean absolute error (bikes)")).properties(height=280),
            width="stretch")
    with c2:
        by_w = err.groupby("weathersit", as_index=False)["abs_error"].mean()
        by_w["weather"] = by_w["weathersit"].map(WEATHER)
        st.altair_chart(
            alt.Chart(by_w).mark_bar(color=GOLD).encode(
                x=alt.X("weather:N", sort=list(WEATHER.values()), title="Weather"),
                y=alt.Y("abs_error:Q", title="Mean absolute error (bikes)")).properties(height=280),
            width="stretch")

    st.subheader("Ten largest misses in the test period")
    worst = err.sort_values("abs_error", ascending=False).head(10)
    worst = worst.assign(predicted=worst["predicted"].round(1), abs_error=worst["abs_error"].round(1))
    st.dataframe(worst, hide_index=True, width="stretch")
    st.caption("Use these hours to decide where extra rebalancing trips are most useful.")
