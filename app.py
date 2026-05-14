import streamlit as st
import numpy as np
import pandas as pd
import joblib
from groq import Groq

# ── Load Models ───────────────────────────────────────────────
xgb_model    = joblib.load('model_xgb.pkl')
clf_model    = joblib.load('model_clf.pkl')
scaler_clf   = joblib.load('scaler_clf.pkl')
zip_mean     = joblib.load('zip_mean.pkl')
feat_names   = joblib.load('feature_names.pkl')
clf_features = joblib.load('clf_features.pkl')

# ── Groq Client ───────────────────────────────────────────────
client_llm = Groq(api_key="YOUR_GROQ_API_KEY_HERE")
# ── LLM Function ──────────────────────────────────────────────
def interpret_price(features, predicted_price, cluster_label):
    prompt = f"""
    You are a real estate expert in the US market.
    
    House details:
    - Size: {features['sqft_living']} sqft
    - Bedrooms: {features['bedrooms']}
    - Bathrooms: {features['bathrooms']}
    - Condition: {features['condition']} out of 5
    - View: {features['view']} out of 4
    - Waterfront: {'Yes' if features['waterfront'] == 1 else 'No'}
    - House Age: {features['house_age']} years
    - Category: {cluster_label}
    - Predicted Price: ${predicted_price:,.0f}
    
    Please answer in 3 short points:
    1. Is the predicted price reasonable?
    2. What are the main factors affecting the price?
    3. Is this a good investment?
    """
    response = client_llm.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300
    )
    return response.choices[0].message.content

# ── UI ────────────────────────────────────────────────────────
st.set_page_config(page_title="Real Estate Predictor", page_icon="🏠", layout="centered")
st.title("🏠 Real Estate Price Predictor")
st.markdown("ادخل بيانات البيت وهنقولك السعر والفئة والتحليل")
st.divider()

# ── Inputs ────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    sqft_living   = st.number_input("المساحة (sqft)", 500, 10000, 1800)
    sqft_lot      = st.number_input("مساحة الأرض (sqft)", 500, 50000, 5000)
    sqft_above    = st.number_input("المساحة فوق الأرض (sqft)", 500, 10000, 1800)
    sqft_basement = st.number_input("البدروم (sqft)", 0, 5000, 0)
    bedrooms      = st.slider("عدد الغرف", 1, 8, 3)
    bathrooms     = st.slider("عدد الحمامات", 1, 6, 2)
    floors        = st.selectbox("عدد الطوابق", [1.0, 1.5, 2.0, 2.5, 3.0])

with col2:
    condition     = st.slider("حالة البيت", 1, 5, 3)
    view          = st.slider("الإطلالة", 0, 4, 0)
    waterfront    = st.selectbox("واجهة مائية؟", [0, 1], format_func=lambda x: "نعم" if x == 1 else "لا")
    yr_built      = st.number_input("سنة البناء", 1900, 2024, 1990)
    was_renovated = st.selectbox("تم التجديد؟", [0, 1], format_func=lambda x: "نعم" if x == 1 else "لا")
    statezip      = st.selectbox("الـ Zip Code", sorted(zip_mean.index.tolist()))

st.divider()

# ── Predict ───────────────────────────────────────────────────
if st.button("🔍 تنبأ بالسعر", use_container_width=True):

    house_age    = 2015 - yr_built
    living_ratio = sqft_living / sqft_lot if sqft_lot > 0 else 0
    has_basement = 1 if sqft_basement > 0 else 0
    zip_encoded  = zip_mean.get(statezip, zip_mean.mean())
    price_per_sqft = 0  # مش بنستخدمه بس لازم يكون موجود

    # ── Regression Features ───────────────────────────────────
    X_input = pd.DataFrame([{
        'statezip_encoded': zip_encoded,
        'sqft_living'     : sqft_living,
        'sqft_lot'        : sqft_lot,
        'sqft_above'      : sqft_above,
        'sqft_basement'   : sqft_basement,
        'floors'          : floors,
        'bedrooms'        : bedrooms,
        'bathrooms'       : bathrooms,
        'condition'       : condition,
        'view'            : view,
        'waterfront'      : waterfront,
        'house_age'       : house_age,
        'was_renovated'   : was_renovated,
        'living_ratio'    : living_ratio,
        'has_basement'    : has_basement,
    }])[feat_names]

    # ── Classification Features ───────────────────────────────
    X_clf = pd.DataFrame([{
        'bedrooms'      : bedrooms,
        'bathrooms'     : bathrooms,
        'sqft_living'   : sqft_living,
        'sqft_lot'      : sqft_lot,
        'floors'        : floors,
        'waterfront'    : waterfront,
        'view'          : view,
        'condition'     : condition,
        'sqft_above'    : sqft_above,
        'sqft_basement' : sqft_basement,
        'yr_built'      : yr_built,
        'yr_renovated'  : was_renovated * yr_built,
        'sale_year'     : 2015,
        'sale_month'    : 6,
        'house_age'     : house_age,
        'was_renovated' : was_renovated,
        'price_per_sqft': price_per_sqft,
    }])[clf_features]

    X_clf_scaled = scaler_clf.transform(X_clf)

    # ── Predict ───────────────────────────────────────────────
    log_price       = xgb_model.predict(X_input)[0]
    predicted_price = np.expm1(log_price)

    # Cluster من السعر
    if predicted_price < 300000:
        cluster_label = 'Budget'
    elif predicted_price < 600000:
        cluster_label = 'Mid-Range'
    else:
        cluster_label = 'Luxury'

    # ── Results ───────────────────────────────────────────────
    st.success(f"### 💰 السعر المتنبأ: ${predicted_price:,.0f}")

    if cluster_label == 'Budget':
        st.error(f"🏠 الفئة: {cluster_label}")
    elif cluster_label == 'Mid-Range':
        st.warning(f"🏡 الفئة: {cluster_label}")
    else:
        st.success(f"🏰 الفئة: {cluster_label}")

    st.divider()

    # ── LLM ───────────────────────────────────────────────────
    with st.spinner("الـ AI بيحلل البيت..."):
        features_dict = {
            'sqft_living' : sqft_living,
            'bedrooms'    : bedrooms,
            'bathrooms'   : bathrooms,
            'condition'   : condition,
            'view'        : view,
            'waterfront'  : waterfront,
            'house_age'   : house_age,
        }
        interpretation = interpret_price(features_dict, predicted_price, cluster_label)

    st.markdown("### 🤖 تحليل الـ AI:")
    st.markdown(interpretation)