import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sb
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, ConfusionMatrixDisplay
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Stock Price Prediction", page_icon="📈", layout="wide")

st.markdown("""
<style>
[data-testid="stMetric"] { background:#f0f4ff; border-radius:8px; padding:10px; }
h1 { color: #1a3c8f; }
h2 { color: #2b5dd6; border-bottom: 2px solid #e0e8ff; padding-bottom:4px; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Stock Price Prediction — ML Dashboard")
st.caption("Upload any OHLCV CSV · Features engineered automatically · Buy/Sell signal predicted")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown("---")

    test_pct = st.slider("Validation split (%)", 5, 30, 10)
    test_size = test_pct / 100

    selected_models = st.multiselect(
        "Models to train",
        ["Logistic Regression", "SVM (poly kernel)", "XGBoost"],
        default=["Logistic Regression", "XGBoost"],
    )

    date_fmt = st.selectbox(
        "Date format in CSV",
        ["%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y", "%d/%m/%Y"],
        index=0,
    )

    st.markdown("---")
    st.info("💡 **AMZN.csv** uses `%Y-%m-%d` (already selected).")

# ── File upload ───────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "📂 Upload Stock CSV  (Date · Open · High · Low · Close · Volume)",
    type="csv",
)

if uploaded is None:
    st.warning("Awaiting CSV upload. Expected columns: **Date, Open, High, Low, Close, Volume**.")
    st.stop()

# ── Load ──────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load(file):
    return pd.read_csv(file)

df_raw = load(uploaded)

for col in ["Open", "High", "Low", "Close", "Volume"]:
    if col not in df_raw.columns:
        st.error(f"Missing required column: **{col}**"); st.stop()

df = df_raw.copy()
if "Adj Close" in df.columns:
    df.drop(columns=["Adj Close"], inplace=True)

# ── Section 1 · Data Overview ─────────────────────────────────────────────────
st.header("1 · Data Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("📅 Rows", f"{df.shape[0]:,}")
c2.metric("🗂 Columns", df.shape[1])
c3.metric("🚫 Nulls", int(df.isnull().sum().sum()))
if "Date" in df.columns:
    dates = pd.to_datetime(df["Date"], format=date_fmt, errors="coerce")
    c4.metric("📆 Date Range", f"{dates.min().year} – {dates.max().year}")

with st.expander("🔍 Raw data preview"):
    st.dataframe(df.head(20), use_container_width=True)

with st.expander("📊 Descriptive statistics"):
    st.dataframe(df.describe(), use_container_width=True)

# ── Section 2 · Price Chart ───────────────────────────────────────────────────
st.header("2 · Close Price Over Time")

if "Date" in df.columns:
    df["_date"] = pd.to_datetime(df["Date"], format=date_fmt, errors="coerce")
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(df["_date"], df["Close"], linewidth=1.2, color="#2b5dd6")
    ax.fill_between(df["_date"], df["Close"], alpha=0.08, color="#2b5dd6")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.set_title("Amazon (AMZN) — Close Price 1997–2020", fontsize=14, fontweight="bold")
    ax.set_ylabel("Price (USD)")
    ax.grid(alpha=0.25, linestyle="--")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ── Section 3 · EDA ───────────────────────────────────────────────────────────
st.header("3 · Exploratory Data Analysis")

feat_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
tab_dist, tab_box, tab_corr = st.tabs(["📉 Distributions", "📦 Box Plots", "🔥 Correlation"])

with tab_dist:
    fig, axes = plt.subplots(1, len(feat_cols), figsize=(18, 4))
    for i, col in enumerate(feat_cols):
        sb.histplot(df[col], ax=axes[i], kde=True, color="#2b5dd6", alpha=0.6)
        axes[i].set_title(col, fontweight="bold"); axes[i].set_xlabel("")
    plt.tight_layout(); st.pyplot(fig); plt.close()

with tab_box:
    fig, axes = plt.subplots(1, len(feat_cols), figsize=(18, 4))
    for i, col in enumerate(feat_cols):
        sb.boxplot(y=df[col], ax=axes[i], color="#2b5dd6")
        axes[i].set_title(col, fontweight="bold")
    plt.tight_layout(); st.pyplot(fig); plt.close()

with tab_corr:
    num_df = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(7, 6))
    sb.heatmap(num_df.corr(), annot=True, fmt=".2f", ax=ax,
               cmap="Blues", linewidths=0.5)
    ax.set_title("Correlation Matrix", fontweight="bold")
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ── Section 4 · Feature Engineering ─────────────────────────────────────────
st.header("4 · Feature Engineering")

if "_date" in df.columns:
    df["day"]   = df["_date"].dt.day
    df["month"] = df["_date"].dt.month
    df["year"]  = df["_date"].dt.year
    df["is_quarter_end"] = np.where(df["month"] % 3 == 0, 1, 0)

    col_l, col_r = st.columns([2, 1])
    with col_l:
        ohlc = [c for c in ["Open","High","Low","Close"] if c in df.columns]
        yearly = df.groupby("year")[ohlc].mean()
        fig, axes = plt.subplots(1, len(ohlc), figsize=(14, 3))
        for i, col in enumerate(ohlc):
            yearly[col].plot.bar(ax=axes[i], color="#2b5dd6", alpha=0.8)
            axes[i].set_title(f"Mean {col} / Year", fontweight="bold", fontsize=9)
            axes[i].tick_params(axis="x", rotation=90, labelsize=7)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_r:
        qe = df.groupby("is_quarter_end")[["Open","Close","Volume"]].mean().T
        st.markdown("**Avg by Quarter-End flag**")
        st.dataframe(qe.rename(columns={0:"Non-Q-End", 1:"Quarter-End"}))
else:
    df["is_quarter_end"] = 0

df["open-close"] = df["Open"] - df["Close"]
df["low-high"]   = df["Low"]  - df["High"]
df["target"]     = np.where(df["Close"].shift(-1) > df["Close"], 1, 0)

col_a, col_b = st.columns(2)
with col_a:
    counts = df["target"].value_counts()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.pie(counts.values, labels=["Sell (0)", "Buy (1)"],
           autopct="%1.1f%%", colors=["#f76c6c", "#2b5dd6"],
           startangle=90, wedgeprops={"edgecolor":"white","linewidth":2})
    ax.set_title("Target Signal Balance", fontweight="bold")
    st.pyplot(fig); plt.close()

with col_b:
    st.markdown("**Engineered features**")
    st.markdown("""
| Feature | Description |
|---|---|
| `open-close` | Open − Close (intraday move direction) |
| `low-high` | Low − High (daily range) |
| `is_quarter_end` | 1 if month is end of a quarter |
| `target` | 1 if next-day close > today's close |
    """)

# ── Section 5 · Model Training ────────────────────────────────────────────────
st.header("5 · Model Training & Evaluation")

if not selected_models:
    st.warning("Select at least one model in the sidebar."); st.stop()

X = df[["open-close", "low-high", "is_quarter_end"]].dropna()
y = df.loc[X.index, "target"]

scaler  = StandardScaler()
X_sc    = scaler.fit_transform(X)
X_train, X_val, y_train, y_val = train_test_split(
    X_sc, y, test_size=test_size, random_state=2024
)

st.markdown(
    f"**Train:** {len(X_train):,} rows &nbsp;|&nbsp; "
    f"**Validation:** {len(X_val):,} rows &nbsp;|&nbsp; "
    f"**Features:** open-close · low-high · is_quarter_end"
)

model_map = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM (poly kernel)":   SVC(kernel="poly", probability=True),
    "XGBoost":             XGBClassifier(eval_metric="logloss", verbosity=0, n_estimators=200),
}

results, trained = [], {}
bar = st.progress(0, text="Training models…")
for idx, name in enumerate(selected_models):
    m = model_map[name]
    m.fit(X_train, y_train)
    trained[name] = m
    tr_auc = roc_auc_score(y_train, m.predict_proba(X_train)[:, 1])
    vl_auc = roc_auc_score(y_val,   m.predict_proba(X_val)[:,   1])
    results.append({
        "Model":     name,
        "Train AUC": round(tr_auc, 4),
        "Val AUC":   round(vl_auc, 4),
        "Overfit?":  "⚠️ Yes" if tr_auc - vl_auc > 0.15 else "✅ No",
    })
    bar.progress((idx + 1) / len(selected_models), text=f"✅ Done: {name}")
bar.empty()

res_df = pd.DataFrame(results)
st.dataframe(
    res_df.style
          .highlight_max(subset=["Val AUC"], color="#d4f0da")
          .highlight_min(subset=["Val AUC"], color="#fde8e8"),
    use_container_width=True,
)

# Confusion matrices
st.subheader("Confusion Matrices — Validation Set")
cm_cols = st.columns(len(trained))
for col, (name, m) in zip(cm_cols, trained.items()):
    with col:
        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_estimator(m, X_val, y_val, ax=ax,
                                              colorbar=False, cmap="Blues")
        ax.set_title(name, fontsize=9, fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ── Section 6 · Live Prediction ───────────────────────────────────────────────
st.header("6 · Latest Signal Prediction")

best_name = res_df.sort_values("Val AUC", ascending=False).iloc[0]["Model"]
best_m    = trained[best_name]
prob      = best_m.predict_proba(X_sc[-1].reshape(1, -1))[0][1]
signal    = "🟢 BUY" if prob >= 0.5 else "🔴 SELL"

s1, s2, s3 = st.columns(3)
s1.metric("Best model", best_name)
s2.metric("Predicted signal", signal)
s3.metric("Buy probability", f"{prob:.2%}")

if "Date" in df.columns:
    st.caption(f"Signal based on data up to **{df['Date'].iloc[-1]}**")

# Rolling probability chart — last 100 days
st.subheader("Rolling Buy Probability — Last 100 Days")
probs_100 = best_m.predict_proba(X_sc[-100:])[:, 1]
x_ax      = list(range(len(probs_100)))

fig, ax = plt.subplots(figsize=(13, 3))
ax.plot(probs_100, color="#2b5dd6", linewidth=1.5, label="Buy probability")
ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Decision boundary (0.5)")
ax.fill_between(x_ax, probs_100, 0.5,
                where=(probs_100 >= 0.5), alpha=0.2, color="#2b5dd6", label="BUY zone")
ax.fill_between(x_ax, probs_100, 0.5,
                where=(probs_100 < 0.5),  alpha=0.2, color="#f76c6c", label="SELL zone")
ax.set_ylabel("P(Buy)"); ax.set_xlabel("Trading days (most recent at right)")
ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(alpha=0.25, linestyle="--")
plt.tight_layout(); st.pyplot(fig); plt.close()

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with Streamlit · scikit-learn · XGBoost · Dataset: Amazon (AMZN) 1997–2020")
