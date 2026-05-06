

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ================================
# PAGE CONFIG
# ================================
st.set_page_config(
    page_title="YouTube Revenue Predictor",
    page_icon="📺",
    layout="wide"
)

# ================================
# LOAD MODEL + COLUMNS
# ================================
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

# ================================
# HEADER
# ================================
st.title("📺 YouTube Ad Revenue Predictor")
st.markdown("Predict your video's revenue using machine learning 🚀")
st.markdown("---")

# ================================
# SIDEBAR INPUT
# ================================
st.sidebar.header("🎯 Enter Video Details")

views = st.sidebar.number_input("Views", min_value=0, value=10000)
likes = st.sidebar.number_input("Likes", min_value=0, value=500)
comments = st.sidebar.number_input("Comments", min_value=0, value=100)

watch_time = st.sidebar.number_input("Watch Time (minutes)", value=20000)
video_length = st.sidebar.number_input("Video Length (minutes)", value=10.0)
subscribers = st.sidebar.number_input("Subscribers", value=50000)

category = st.sidebar.selectbox(
    "Category",
    ["Entertainment", "Gaming", "Lifestyle", "Music", "Tech"]
)

device = st.sidebar.selectbox(
    "Device",
    ["Mobile", "TV", "Tablet"]
)

country = st.sidebar.selectbox(
    "Country",
    ["CA", "DE", "IN", "UK", "US"]
)

# ================================
# FEATURE ENGINEERING
# ================================
engagement_rate = (likes + comments) / views if views != 0 else 0

# ================================
# PREPARE INPUT DATA
# ================================
input_dict = {
    'views': views,
    'likes': likes,
    'comments': comments,
    'watch_time_minutes': watch_time,
    'video_length_minutes': video_length,
    'subscribers': subscribers,
    'engagement_rate': engagement_rate,
    'day': 1,
    'month': 1,
    'year': 2024
}

input_df = pd.DataFrame([input_dict])

# Add missing columns
for col in columns:
    if col not in input_df.columns:
        input_df[col] = 0

# One-hot encoding
input_df[f'category_{category}'] = 1
input_df[f'device_{device}'] = 1
input_df[f'country_{country}'] = 1

# Ensure correct order
input_df = input_df[columns]

# ================================
# LAYOUT
# ================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("📥 Input Summary")
    st.dataframe(input_df)

with col2:
    st.subheader("📊 Engagement Insight")
    st.metric("Engagement Rate", f"{engagement_rate:.4f}")

st.markdown("---")

# ================================
# PREDICTION + CHARTS
# ================================
if st.button("🚀 Predict Revenue"):

    prediction = model.predict(input_df)[0]

    st.markdown("## 💰 Predicted Revenue")
    st.metric(label="Estimated Ad Revenue", value=f"${prediction:.2f}")

    # Insight message
    if prediction > 500:
        st.success("🔥 High revenue potential video!")
    elif prediction > 200:
        st.info("👍 Moderate performance expected.")
    else:
        st.warning("⚠️ Low revenue — improve engagement.")

    st.markdown("---")

    # ================================
    # 📊 CHART 1: Engagement Breakdown
    # ================================
    st.subheader("📊 Engagement Breakdown")

    fig1, ax1 = plt.subplots()
    ax1.bar(["Likes", "Comments"], [likes, comments])
    ax1.set_title("Likes vs Comments")
    st.pyplot(fig1)

    # ================================
    # 📈 CHART 2: Views vs Revenue Trend
    # ================================
    st.subheader("📈 Views vs Predicted Revenue")

    views_range = [views * i for i in [0.5, 0.75, 1, 1.25, 1.5]]
    revenue_preds = []

    for v in views_range:
        temp = input_df.copy()
        temp["views"] = v
        revenue_preds.append(model.predict(temp)[0])

    fig2, ax2 = plt.subplots()
    ax2.plot(views_range, revenue_preds, marker='o')
    ax2.set_xlabel("Views")
    ax2.set_ylabel("Revenue")
    ax2.set_title("Revenue Trend")
    st.pyplot(fig2)

    # ================================
    # 📊 CHART 3: FEATURE IMPORTANCE
    # ================================
    if hasattr(model, "feature_importances_"):
        st.subheader("📊 Feature Importance")

        importance = model.feature_importances_
        feature_names = input_df.columns

        imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        }).sort_values(by="Importance", ascending=False).head(10)

        fig3, ax3 = plt.subplots()
        ax3.barh(imp_df["Feature"], imp_df["Importance"])
        ax3.invert_yaxis()
        ax3.set_title("Top 10 Important Features")
        st.pyplot(fig3)

    st.markdown("---")

    # ================================
    # RECOMMENDATIONS
    # ================================
    st.subheader("📌 Recommendations")

    st.write("""
    - Increase engagement (likes + comments)
    - Improve watch time for better retention
    - Target high-value countries (US, UK)
    - Choose high-performing categories
    """)

# ================================
# FOOTER
# ================================
st.markdown("---")
st.caption("Built with ❤️ using Machine Learning & Streamlit")