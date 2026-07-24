"""ShopKart Profit Prediction — Streamlit Web App."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# File locations — match the project root (no "models/" subfolder, .pkl not .joblib)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "decision_tree_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
SCALE_COLS_PATH = BASE_DIR / "scale_columns.joblib"
FEATURE_COLS_PATH = BASE_DIR / "feature_columns.joblib"

CITIES = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Jaipur", "Lucknow", "Mumbai", "Pune"]
CATEGORIES = ["Beauty", "Electronics", "Fashion", "Furniture", "Grocery", "Sports"]
GENDERS = ["Male", "Female"]

CATEGORY_ICONS = {
    "Beauty": "💄", "Electronics": "🔌", "Fashion": "👗",
    "Furniture": "🛋️", "Grocery": "🛒", "Sports": "🏸",
}


# ---------------------------------------------------------------------------
# Styling — clean, single accent color, minimal motion
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        .stApp { background: #f7f8fb; }

        .app-header {
            background: #111827;
            padding: 1.9rem 2.2rem; border-radius: 14px; color: white;
            margin-bottom: 1.4rem;
        }
        .app-header h1 {
            margin: 0; font-size: 1.7rem; font-weight: 700;
            font-family: 'Space Grotesk', sans-serif;
        }
        .app-header p { margin: .35rem 0 0 0; color: #9ca3af; font-size: .95rem; }

        .card {
            background: white; border-radius: 14px; padding: 1.4rem 1.5rem;
            box-shadow: 0 1px 3px rgba(16,24,40,0.06), 0 1px 2px rgba(16,24,40,0.04);
            border: 1px solid #eef0f3;
            margin-bottom: 1rem;
        }
        .card h3 { margin-top: 0; font-size: 1.02rem; color: #111827; }
        .card p { color: #6b7280; font-size: .92rem; }

        .verdict {
            border-radius: 14px; padding: 1.6rem 1.6rem; text-align: center; margin-bottom: 1.1rem;
            border: 1px solid;
        }
        .verdict-high { background: #f0fdf6; border-color: #bbf7d3; }
        .verdict-low  { background: #fff7ed; border-color: #fed7aa; }
        .verdict-emoji { font-size: 2.2rem; }
        .verdict-label {
            font-size: 1.5rem; font-weight: 700; margin: .25rem 0 .1rem 0;
            font-family: 'Space Grotesk', sans-serif;
        }
        .verdict-high .verdict-label { color: #047857; }
        .verdict-low .verdict-label { color: #c2410c; }
        .verdict-sub { color: #6b7280; font-size: .92rem; }

        .tile-row { display: flex; gap: .8rem; margin-bottom: 1rem; flex-wrap: wrap; }
        .tile {
            flex: 1; min-width: 150px; border-radius: 12px; padding: .95rem 1.05rem;
            background: white; border: 1px solid #eef0f3;
        }
        .tile-label { font-size: .74rem; color: #6b7280; font-weight: 600; text-transform: uppercase; letter-spacing: .03em; }
        .tile-value { font-size: 1.3rem; font-weight: 700; margin-top: .1rem; color: #111827; font-family: 'Space Grotesk', sans-serif; }

        .gauge-track { background: #e5e7eb; border-radius: 999px; height: 12px; width: 100%; overflow: hidden; }
        .gauge-fill { height: 100%; border-radius: 999px; }

        .chip-row { display: flex; flex-wrap: wrap; gap: .45rem; margin: .3rem 0 1rem 0; }
        .chip {
            padding: .3rem .7rem; border-radius: 8px; font-size: .8rem; font-weight: 600;
            background: #f3f4f6; color: #374151; border: 1px solid #e5e7eb;
        }

        section[data-testid="stSidebar"] { background: #111827; }
        section[data-testid="stSidebar"] * { color: #e5e7eb !important; }
        section[data-testid="stSidebar"] h2 { color: white !important; font-size: 1.05rem !important; }

        div.stButton > button {
            border-radius: 10px; font-weight: 600; padding: .65rem 1rem;
            background: #2563eb !important; border: none !important; color: white !important;
        }
        div.stButton > button:hover { background: #1d4ed8 !important; }

        [data-testid="stMetric"] {
            background: white; border-radius: 10px; padding: .5rem .7rem;
            border: 1px solid #eef0f3;
        }

        .stTabs [aria-selected="true"] { color: #2563eb !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def gauge_bar(prob_high: float):
    pct = round(prob_high * 100, 1)
    color = "#059669" if prob_high >= 0.5 else "#ea580c"
    st.markdown(
        f"""
        <div>
            <div style="display:flex; justify-content:space-between; font-size:.82rem; color:#6b7280; margin-bottom:6px;">
                <span>Low Profit</span><span>High Profit</span>
            </div>
            <div class="gauge-track"><div class="gauge-fill" style="width:{pct}%; background:{color};"></div></div>
            <div style="text-align:center; margin-top:8px; font-weight:700; color:{color}; font-size:1.02rem;">
                {pct}% High-Profit Probability
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def input_chips(record: dict):
    chips = [
        f"{CATEGORY_ICONS.get(record['Category'], '')} {record['Category']}",
        f"📍 {record['City']}",
        f"👤 {record['Gender']}, {record['Customer_Age']}y",
        f"⭐ {record['Rating']}/5",
        f"🏷️ {record['Discount']}% off",
    ]
    html = '<div class="chip-row">' + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model artifacts & preprocessing
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    missing = [p.name for p in (MODEL_PATH, SCALER_PATH, SCALE_COLS_PATH, FEATURE_COLS_PATH) if not p.exists()]
    if missing:
        st.error(
            "Missing required file(s): " + ", ".join(missing) +
            ". Make sure they're saved in the same folder as app.py "
            "(re-run the model-saving step in your notebook if needed)."
        )
        st.stop()
    return (
        joblib.load(MODEL_PATH),
        joblib.load(SCALER_PATH),
        joblib.load(SCALE_COLS_PATH),
        joblib.load(FEATURE_COLS_PATH),
    )


def preprocess_input(record: dict, scaler, scale_columns: list, feature_columns: list) -> pd.DataFrame:
    df = pd.DataFrame([record])

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"],
        format="%d-%m-%y",
        errors="coerce"
    )

    df.loc[(df["Customer_Age"] < 18) | (df["Customer_Age"] > 80), "Customer_Age"] = df["Customer_Age"].median()
    df.loc[df["Qty"] <= 0, "Qty"] = 1
    df.loc[(df["Discount"] < 0) | (df["Discount"] > 100), "Discount"] = 0
    df.loc[df["Delivery"] < 0, "Delivery"] = 1

    df["Month"] = df["Order_Date"].dt.month
    df["Year"] = df["Order_Date"].dt.year
    df["Day_of_Week"] = df["Order_Date"].dt.dayofweek
    df["Weekend"] = df["Day_of_Week"].isin([5, 6]).astype(int)

    df["Profit_Margin"] = (df["Profit"] / df["Sales"]) * 100
    df["Revenue_per_Item"] = df["Sales"] / df["Qty"]

    df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

    df = pd.get_dummies(
        df,
        columns=["City", "Category"],
        drop_first=True
    )

    # Create any missing columns BEFORE scaling
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    for col in scale_columns:
        if col not in df.columns:
            df[col] = 0

    # Scale only existing columns
    df[scale_columns] = scaler.transform(df[scale_columns])

    return df[feature_columns]
# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="ShopKart Profit Predictor", page_icon="🛒", layout="wide")
    inject_css()

    st.markdown(
        """
        <div class="app-header">
            <h1>🛒 ShopKart Profit Category Predictor</h1>
            <p>Estimate whether an order will land as High Profit or Low Profit before it's dispatched.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, scaler, scale_columns, feature_columns = load_artifacts()

    with st.sidebar:
        st.markdown("## 📋 Order Details")

        st.markdown("**Customer**")
        order_date = st.date_input("Order Date")
        customer_age = st.number_input("Customer Age", min_value=18, max_value=80, value=30)
        gender = st.selectbox("Gender", GENDERS)
        city = st.selectbox("City", CITIES)

        st.markdown("**Product**")
        category = st.selectbox(
            "Category", CATEGORIES,
            format_func=lambda c: f"{CATEGORY_ICONS.get(c, '')} {c}",
        )
        qty = st.number_input("Quantity", min_value=1, value=1)
        unit_price = st.number_input("Unit Price (₹)", min_value=1, value=5000)
        discount = st.slider("Discount (%)", min_value=0, max_value=100, value=10)

        st.markdown("**Fulfilment**")
        shipping = st.number_input("Shipping Cost (₹)", min_value=0, value=150)
        delivery = st.number_input("Delivery Days", min_value=1, max_value=15, value=5)
        rating = st.slider("Customer Rating", min_value=1, max_value=5, value=4)

        sales = qty * unit_price * (1 - discount / 100)
        profit_estimate = sales * 0.12

        st.markdown("---")
        st.metric("Estimated Sales", f"₹{sales:,.2f}")

        predict_clicked = st.button("Predict Profit Category", type="primary", use_container_width=True)

    if not predict_clicked:
        col1, col2 = st.columns([1.3, 1])
        with col1:
            st.markdown(
                """
                <div class="card">
                    <h3>👋 Get started</h3>
                    <p>Fill in the order details in the sidebar and click
                    <b>Predict Profit Category</b> to see the model's verdict, confidence,
                    and the exact features it used.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                """
                <div class="card">
                    <h3>ℹ️ How it works</h3>
                    <p>Sales and profit are estimated from quantity, unit price and discount,
                    then engineered features (month, weekend flag, profit margin, revenue
                    per item, etc.) are built and fed into the trained classifier.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return

    record = {
        "Order_Date": order_date.strftime("%d-%m-%y"),
        "Customer_Age": customer_age,
        "Gender": gender,
        "City": city,
        "Category": category,
        "Qty": qty,
        "Unit Price": unit_price,
        "Discount": discount,
        "Shipping": shipping,
        "Delivery": delivery,
        "Sales": sales,
        "Profit": profit_estimate,
        "Rating": rating,
    }

    x_new = preprocess_input(record, scaler, scale_columns, feature_columns)
    prediction = model.predict(x_new)[0]
    proba = model.predict_proba(x_new)[0]
    is_high = prediction == 1

    input_chips(record)

    verdict_class = "verdict-high" if is_high else "verdict-low"
    emoji = "🎉" if is_high else "🔍"
    label = "High Profit" if is_high else "Low Profit"
    st.markdown(
        f"""
        <div class="verdict {verdict_class}">
            <div class="verdict-emoji">{emoji}</div>
            <div class="verdict-label">{label}</div>
            <div class="verdict-sub">Model confidence: {proba[prediction] * 100:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="tile-row">
            <div class="tile"><div class="tile-label">Prediction</div>
                <div class="tile-value">{"High Profit" if is_high else "Low Profit"}</div></div>
            <div class="tile"><div class="tile-label">Confidence</div>
                <div class="tile-value">{proba[prediction]*100:.1f}%</div></div>
            <div class="tile"><div class="tile-label">Est. Sales</div>
                <div class="tile-value">₹{sales:,.0f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gauge_bar(proba[1])

    st.markdown("### 🔍 Behind the Prediction")
    tab1, tab2 = st.tabs(["📥 Raw Input", "⚙️ Preprocessed Features"])
    with tab1:
        st.dataframe(pd.DataFrame([record]), use_container_width=True)
    with tab2:
        st.dataframe(x_new, use_container_width=True)


if __name__ == "__main__":
    main()
