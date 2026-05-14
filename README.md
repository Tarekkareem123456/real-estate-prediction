# 🏠 Real Estate Price Prediction System

An end-to-end Data Science project that predicts house prices in Washington State using Machine Learning and LLM interpretation.

---

## 📌 Problem Statement

Real estate pricing is complex and depends on dozens of factors. This project builds a complete ML pipeline that:
- Groups properties into meaningful categories (Budget / Mid-Range / Luxury)
- Classifies new properties into the right category
- Predicts the price with high accuracy
- Uses an LLM to explain **why** the price was predicted

---

## 📊 Dataset

- **Source:** Washington State Real Estate Dataset
- **Size:** 4,600 properties · 18 features
- **Location:** Seattle area (2014–2015)

---

## 🛠️ Pipeline

| Step | Description |
|------|-------------|
| 1. Data Cleaning | Missing values, outliers (IQR capping), type casting |
| 2. Feature Engineering | house_age, living_ratio, has_basement, sale_season |
| 3. EDA | Correlations, distributions, business insights |
| 4. Clustering | K-Means (K=3) → Budget / Mid-Range / Luxury |
| 5. Classification | Logistic Regression → 96% accuracy |
| 6. Regression | XGBoost → R²: 80.5% · MAPE: 16% |
| 7. LLM Interpretation | Groq + Llama 3.1 → explains predicted price |
| 8. Deployment | Streamlit web application |

---

## 🏆 Results

| Model | Metric | Value |
|-------|--------|-------|
| K-Means Clustering | Segments | 3 clean clusters |
| Logistic Regression | Accuracy | 96.35% |
| XGBoost Regression | R² Score | 80.51% |
| XGBoost Regression | MAPE | 15.90% |
| XGBoost Regression | MAE | $74,759 |

---

## 🔍 Key Insights

- **Location is #1** — zip code (Target Encoded) had 30% feature importance
- **Size matters** — sqft_living had 25% importance
- **Waterfront premium** — waterfront properties sell for 2–3x more
- **Spring/Summer peak** — higher prices in warmer months
- **Condition pays off** — condition 4–5 adds 15–20% premium

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/real-estate-prediction.git
cd real-estate-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 🧰 Technologies

| Library | Usage |
|---------|-------|
| Pandas / NumPy | Data manipulation |
| Scikit-learn | Clustering, Classification, Preprocessing |
| XGBoost | Price Regression |
| Groq (Llama 3.1) | LLM Price Interpretation |
| Matplotlib / Seaborn | Visualization |
| Streamlit | Web Deployment |
| Joblib | Model saving |

---

## 📁 Project Structure

```
real-estate-prediction/
│
├── RealState.ipynb          # Full ML pipeline notebook
├── app.py                   # Streamlit web application
├── data.csv                 # Raw dataset
│
├── model_xgb.pkl            # XGBoost regression model
├── model_clf.pkl            # Logistic regression classifier
├── scaler_clf.pkl           # StandardScaler for classification
├── zip_mean.pkl             # Target encoding for zip codes
├── feature_names.pkl        # Regression feature names
├── clf_features.pkl         # Classification feature names
│
└── RealEstate_Presentation.pptx  # Project presentation
```

---

## 👤 Author

**Tarek** — Computer Science Graduate  
[GitHub](https://github.com/Tarekkareem123456)
