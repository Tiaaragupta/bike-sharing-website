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


def _chart_theme():
    """Readable chart text and grid lines on the dark page."""
    return {"config": {
        "view": {"strokeWidth": 0},
        "axis": {"labelColor": "#C9D1D9", "titleColor": "#9CA3AF",
                 "gridColor": "rgba(255,255,255,0.07)", "domainColor": "rgba(255,255,255,0.18)",
                 "tickColor": "rgba(255,255,255,0.18)"},
        "legend": {"labelColor": "#C9D1D9", "titleColor": "#9CA3AF"},
        "title": {"color": "#E5E7EB"},
    }}


alt.themes.register("bike_dark", _chart_theme)
alt.themes.enable("bike_dark")

st.set_page_config(page_title="Bike-Sharing Demand Prediction", page_icon="🚲", layout="wide")

st.markdown("""
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap");
html, body, [class*="css"], .stMarkdown, p, label, li, td, th, span {
    font-family: "Inter", "Segoe UI", Arial, sans-serif !important;
}
h1, h2, h3, h4 { font-family: "Inter", "Segoe UI", Arial, sans-serif !important; letter-spacing: -0.01em; }
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1200px;}
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: none; background: rgba(255,255,255,0.05);
       padding: 6px; border-radius: 14px; width: fit-content; margin-bottom: 8px; }
.stTabs [data-baseweb="tab-highlight"] { display: none; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab"] { padding: 9px 18px; border-radius: 10px; font-weight: 600; height: auto; }
.stTabs [aria-selected="true"] { background: rgba(255,255,255,0.10) !important; color: #FFFFFF !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: transparent !important; }
h3 { font-weight: 700 !important; margin-top: 0.4rem !important; }
.hero {background: linear-gradient(120deg, #17212E 0%, #2F5F6B 55%, #3E6F7C 100%);
       color: white; padding: 36px 40px; border-radius: 24px; margin-bottom: 24px;
       box-shadow: 0 14px 40px rgba(0,0,0,0.35); position: relative; overflow: hidden;}
.hero::after {content: ""; position: absolute; right: -70px; top: -90px; width: 280px; height: 280px;
       border-radius: 50%; background: radial-gradient(circle, rgba(233,201,107,0.28), rgba(233,201,107,0));}
.hero::before {content: ""; position: absolute; right: 120px; bottom: -120px; width: 220px; height: 220px;
       border-radius: 50%; background: radial-gradient(circle, rgba(143,193,204,0.22), rgba(143,193,204,0));}
.hero .badge {display: inline-block; background: rgba(201,162,67,0.18); color: #E9C96B;
       border: 1px solid rgba(201,162,67,0.45); padding: 4px 12px; border-radius: 999px;
       font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em; margin-bottom: 12px;}
.hero h1 {color: white; margin: 0; font-size: 2.4rem; font-weight: 700;}
.hero p {color: #D7E3E7; margin: 8px 0 0 0; font-size: 1.05rem; line-height: 1.5;}
.kpi {background: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.02));
      border: 1px solid rgba(255,255,255,0.10); border-top: 3px solid var(--accent, #3E6F7C);
      border-radius: 16px; padding: 18px 20px; min-height: 132px; box-shadow: 0 6px 18px rgba(0,0,0,0.18);}
.kpi .value {color: var(--accent, #3E6F7C); filter: brightness(1.35);}
.kpi .label {color: #9CA3AF; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.06em;}
.kpi .value {font-size: 1.8rem; font-weight: 700; margin: 6px 0 4px 0; line-height: 1.15;}
.kpi .note {color: #9CA3AF; font-size: 0.9rem;}
.result {border-radius: 18px; padding: 24px 28px; color: white; margin-top: 10px; box-shadow: 0 8px 24px rgba(0,0,0,0.2);}
.result .big {font-size: 3.2rem; font-weight: 700; line-height: 1.05; margin: 4px 0;}
.result .sub {font-size: 1.02rem; opacity: 0.95;}
.intro {color: #9CA3AF; font-size: 0.98rem; margin: -6px 0 18px 0; line-height: 1.55;}
.gap {border-left: 4px solid #C9A243; padding: 12px 16px; margin: 10px 0;
      background: rgba(255,255,255,0.04); border-radius: 10px; line-height: 1.5;}
.step {display: inline-block; border: 1px solid rgba(62,111,124,0.9); border-radius: 14px;
       padding: 12px 16px; margin: 4px; text-align: center; min-width: 140px; background: rgba(62,111,124,0.08);}
.step b {display: block; color: #8FC1CC; font-size: 1.05rem;}
.footer {margin-top: 36px; padding-top: 16px; border-top: 1px solid rgba(255,255,255,0.08);
         color: #7C8794; font-size: 0.85rem; text-align: center;}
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
accents = [TEAL, GOLD, "#6B8E9B", "#D9825B"]
for (col, label, value, note), accent in zip(kpis, accents):
    col.markdown(
        f'<div class="kpi" style="--accent:{accent}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="label">{note}</div></div>',
        unsafe_allow_html=True)

st.write("")
tab_predict, tab_explore, tab_compare, tab_errors = st.tabs(
    ["Predict", "Explore demand", "Model comparison", "Error analysis"])

# ---------- Predict ----------
with tab_predict:
    st.subheader("Predict rentals for one hour")
    st.markdown('<div class="intro">Pick a day, time and weather. The Random Forest model estimates how many bikes will be rented in that hour.</div>', unsafe_allow_html=True)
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
    st.markdown('<div class="intro">Average rentals by hour, weekday and weather across all records. Peaks show the commuting hours.</div>', unsafe_allow_html=True)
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
    st.markdown('<div class="intro">Each model is trained on the first 80% of hours and scored on the last 20%. Lower error is better.</div>', unsafe_allow_html=True)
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
    st.markdown('<div class="intro">Average miss in bikes by hour and by weather. Use this to decide where extra rebalancing helps most.</div>', unsafe_allow_html=True)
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

st.markdown(
    '<div class="footer">Tiaara Gupta [ENG24CT0061] &middot; CST Department &middot; '
    'Dayananda Sagar University, School of Engineering</div>',
    unsafe_allow_html=True)
