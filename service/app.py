from fastapi import FastAPI, Query, HTTPException, Body
from .schemas import Transaction
from .db import init_db, insert_fraud, list_frauds
from pathlib import Path
import joblib, json, uuid, datetime as dt
import pandas as pd
import numpy as np
import logging
import sys

def get_logger(name: str = "fraud_service") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    handler = logging.StreamHandler(sys.stdout)
    fmt = "[%(asctime)s] %(levelname)s %(name)s - %(message)s"
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger

LOGGER = get_logger("fraud_service")

ART_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_PATH = ART_DIR / "model_pipeline.joblib"
THRESH_PATH = ART_DIR / "threshold.json"

app = FastAPI(title="SCB Fraud Detector API", version="1.0.0")

@app.on_event("startup")
def _startup():
    try:
        init_db()
        app.state.db_ok = True
    except Exception as e:
        LOGGER.error("Database init failed; running in degraded mode. Error: %s", e)
        app.state.db_ok = False
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run training first.")
    if not THRESH_PATH.exists():
        raise RuntimeError(f"Threshold not found at {THRESH_PATH}. Run evaluation first.")
    app.state.model = joblib.load(MODEL_PATH)
    with open(THRESH_PATH, 'r') as f:
        app.state.threshold = float(json.load(f)["threshold"])

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": bool(app.state.model),
        "threshold": app.state.threshold,
        "db_status": "ok" if getattr(app.state, "db_ok", False) else "degraded"
    }

def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df['hour'] = df['time_ind'] % 24
    df['day'] = (df['time_ind'] // 24) % 7
    df['log_amount'] = np.log1p(df['amount'])
    df['src_delta'] = df['src_new_bal'] - df['src_bal']
    df['dst_delta'] = df['dst_new_bal'] - df['dst_bal']
    df['src_mismatch'] = (np.abs(df['src_delta'] + df['amount']) > 1e-6).astype(int)
    df['dst_mismatch'] = (np.abs(df['dst_delta'] - df['amount']) > 1e-6).fillna(False).astype(int)
    df['amt_over_srcbal'] = df['amount'] / (np.abs(df['src_bal']) + 1.0)
    df['amt_over_dstbal'] = df['amount'] / (np.abs(df['dst_bal']) + 1.0)
    return df

@app.post("/predict")
def predict(tx: Transaction):
    # Single-row DataFrame with original schema
    data = tx.model_dump()
    df = pd.DataFrame([data])
    df = _engineer_features(df)

    proba = float(app.state.model.predict_proba(df)[:,1][0])
    pred = int(proba >= app.state.threshold)

    result = {
        "prediction": pred,
        "proba": proba,
        "threshold": app.state.threshold,
        "persisted": False
    }

    if pred == 1:
        record = {
            "id": str(uuid.uuid4()),
            "time_ind": int(tx.time_ind),
            "transac_type": tx.transac_type,
            "amount": float(tx.amount),
            "src_acc": tx.src_acc,
            "dst_acc": tx.dst_acc,
            "proba": proba,
            "prediction": pred,
            "status": "new",
            "created_at": dt.datetime.utcnow().isoformat() + "Z"
        }
        if getattr(app.state, "db_ok", False):
            try:
                insert_fraud(record)
                result["persisted"] = True
            except Exception as e:
                LOGGER.error("DB insert failed; returning prediction without persistence. Error: %s", e)
                app.state.db_ok = False
                result["warning"] = "db_unavailable"
        else:
            result["warning"] = "db_unavailable"

    return result

@app.get("/frauds")
def frauds(limit: int = Query(100, ge=1, le=1000), status: str | None = None):
    if not getattr(app.state, "db_ok", False):
        raise HTTPException(status_code=503, detail="Database unavailable")
    try:
        return {"items": list_frauds(limit=limit, status=status)}
    except Exception as e:
        LOGGER.error("DB read failed: %s", e)
        raise HTTPException(status_code=503, detail="Database error")