# api/main.py
from fastapi import FastAPI
from pydantic import BaseModel

# ==== PATCH cho joblib: định nghĩa lại add_features giống notebook ====
import numpy as np
import pandas as pd
import __main__  # để gắn hàm vào module __main__

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # các feature đã dùng trong notebook
    if {"chol","age"}.issubset(out.columns):
        out["chol_per_age"] = out["chol"] / out["age"].replace(0, np.nan)
    if {"trestbps","age"}.issubset(out.columns):
        out["bps_per_age"]  = out["trestbps"] / out["age"].replace(0, np.nan)
    if {"thalach","age"}.issubset(out.columns):
        out["hr_ratio"]     = out["thalach"] / out["age"].replace(0, np.nan)
    if "age" in out.columns:
        # đúng như trong notebook: 5 bins, labels=False
        out["age_bin"] = pd.cut(out["age"], bins=5, labels=False).astype("Int64")
    return out

# GẮN vào __main__ để joblib tìm thấy khi unpickle FunctionTransformer
__main__.add_features = add_features
# =====================================================================

# ==== Load model pipeline (dùng path ổn định theo file) ====
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]  # thư mục gốc dự án (LAB1)
MODEL_PATH = BASE_DIR / "models" / "artifacts" / "model_pipeline.joblib"
model = joblib.load(MODEL_PATH)

# ==== Schema input ====
class PatientFeatures(BaseModel):
    age: float
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

app = FastAPI(title="Heart Disease Prediction API")

@app.get("/")
def home():
    return {"msg": "Heart Disease Prediction API is running 🚀"}

@app.post("/predict")
def predict(data: PatientFeatures):
    import pandas as pd
    # giữ tên cột như lúc train
    X = pd.DataFrame([data.dict()])  
    
    proba = model.predict_proba(X)[0, 1]
    pred = int(proba >= 0.5)
    return {
        "prediction": pred,
        "confidence": float(proba),
        "label": "Heart Disease" if pred else "No Heart Disease"
    }

@app.get("/health")
def health():
    return {"status": "ok"}


# Loại bỏ endpoint GET /predict trùng lặp vì đã có POST /predict
from fastapi.responses import RedirectResponse

@app.get("/docs-redirect")
async def redirect_to_docs():
    return RedirectResponse(url="/docs")
