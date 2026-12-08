from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pickle
import uvicorn
import numpy as np
import pandas as pd
from pydantic import BaseModel
from datetime import datetime
import tensorflow as tf

app = FastAPI()

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:5173"],
#     allow_methods=["POST", "GET"],
#     allow_headers=["*"],
# )

allow_origins=[
    "http://localhost:5173",
    "https://credit-card-fraud-detection-using-m-kohl.vercel.app",
],

# ── LightGBM ──────────────────────────────────────────────────────────────
lgbm_model  = joblib.load("saved_models/fraud_model.joblib")
le_category = joblib.load("saved_models/le_category.joblib")
le_gender   = joblib.load("saved_models/le_gender.joblib")

# ── Custom metric (needed even with compile=False on some TF versions) ────
def f1_metric(y_true, y_pred):
    y_pred    = tf.round(y_pred)
    tp        = tf.reduce_sum(tf.cast(y_true * y_pred, tf.float32))
    fp        = tf.reduce_sum(tf.cast((1 - y_true) * y_pred, tf.float32))
    fn        = tf.reduce_sum(tf.cast(y_true * (1 - y_pred), tf.float32))
    precision = tp / (tp + fp + tf.keras.backend.epsilon())
    recall    = tp / (tp + fn + tf.keras.backend.epsilon())
    return 2 * precision * recall / (precision + recall + tf.keras.backend.epsilon())

# ── MLP (Keras) ───────────────────────────────────────────────────────────
mlp_model = tf.keras.models.load_model(
    "saved_models/fraud_model.keras",
    custom_objects={"f1_metric": f1_metric},
    compile=False
)

with open("saved_models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("saved_models/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

with open("saved_models/feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

print("✅ LightGBM loaded")
print("✅ Keras MLP loaded")
print("✅ MLP feature names:", feature_names)


class TransactionInput(BaseModel):
    model_type: str              # "lgbm" or "mlp"
    trans_date_trans_time: str   # "2019-02-03 10:29:27"
    amt: float
    category: str
    gender: str
    city_pop: int
    lat: float
    long: float
    merch_lat: float
    merch_long: float


def euclidean_distance(lat1, lon1, lat2, lon2):
    """Simple Euclidean distance — matches training notebook exactly"""
    return float(np.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2))


def build_features_lgbm(data: TransactionInput) -> np.ndarray:
    """9 features for LightGBM — Unix timestamp"""
    dt = datetime.strptime(data.trans_date_trans_time, "%Y-%m-%d %H:%M:%S")
    unix_timestamp = int(dt.timestamp())

    try:
        cat_enc = int(le_category.transform([data.category])[0])
        gen_enc = int(le_gender.transform([data.gender])[0])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Unknown label: {str(e)}")

    return np.array([[
        unix_timestamp,
        data.amt,
        cat_enc,
        gen_enc,
        data.city_pop,
        data.lat,
        data.long,
        data.merch_lat,
        data.merch_long,
    ]], dtype=np.float64)


def build_features_mlp(data: TransactionInput) -> pd.DataFrame:
    """10 engineered features for MLP — exact column names scaler was fitted on"""
    dt = datetime.strptime(data.trans_date_trans_time, "%Y-%m-%d %H:%M:%S")

    try:
        cat_enc = int(encoders["category"].transform([data.category])[0])
        gen_enc = int(encoders["gender"].transform([data.gender])[0])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Unknown label: {str(e)}")

    # Engineered features — must match training notebook exactly
    hour           = dt.hour
    day_of_week    = dt.weekday()          # 0=Monday … 6=Sunday
    month          = dt.month
    amount_per_pop = data.amt / (data.city_pop + 1)   # avoid div-by-zero
    log_amount     = float(np.log1p(data.amt))         # log(1 + amt)
    distance       = euclidean_distance(data.lat, data.long, data.merch_lat, data.merch_long)

    return pd.DataFrame([{
        "category":       cat_enc,
        "amt":            data.amt,
        "gender":         gen_enc,
        "city_pop":       data.city_pop,
        "hour":           hour,
        "day_of_week":    day_of_week,
        "month":          month,
        "amount_per_pop": amount_per_pop,
        "log_amount":     log_amount,
        "distance":       distance,
    }])


@app.post("/predict")
def predict(data: TransactionInput):

    if data.model_type == "lgbm":
        features    = build_features_lgbm(data)
        raw         = lgbm_model.predict(features)
        probability = float(raw[0])
        model_label = "LightGBM"

    elif data.model_type == "mlp":
        df_input        = build_features_mlp(data)
        features_scaled = scaler.transform(df_input)
        raw             = mlp_model.predict(features_scaled, verbose=0)
        probability     = float(raw[0][0] if raw.ndim == 2 else raw[0])
        model_label     = "MLP Neural Network"

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model_type '{data.model_type}'. Use 'lgbm' or 'mlp'."
        )

    is_fraud = int(probability > 0.5)
    return {
        "is_fraud":          is_fraud,
        "fraud_probability": round(probability, 4),
        "label":             "Fraud" if is_fraud == 1 else "Legit",
        "model_used":        model_label
    }


@app.get("/labels")
def get_labels():
    return {
        "categories": le_category.classes_.tolist(),
        "genders":    le_gender.classes_.tolist()
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)