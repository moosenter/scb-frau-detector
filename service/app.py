from fastapi import FastAPI, Query
from .schemas import Transaction
from .db import init_db, insert_fraud, list_frauds
from pathlib import Path
import joblib, json, uuid, datetime as dt
import pandas as pd
import numpy as np

ART_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_PATH = ART_DIR / "model_pipeline.joblib"
THRESH_PATH = ART_DIR / "threshold.json"

app = FastAPI(title="SCB Fraud Detector API", version="1.0.0")

@app.on_event("startup")
def _startup():
    init_db()
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run training first.")
    if not THRESH_PATH.exists():
        raise RuntimeError(f"Threshold not found at {THRESH_PATH}. Run evaluation first.")
    app.state.model = joblib.load(MODEL_PATH)
    with open(THRESH_PATH, 'r') as f:
        app.state.threshold = float(json.load(f)["threshold"])

@app.get("/health")
def health():
    return {"status": "ok", "threshold": app.state.threshold}

@app.post("/predict")
def predict(tx: Transaction):
    # Single-row DataFrame with original schema
    data = tx.model_dump()
    df = pd.DataFrame([data])

    # Derived features (mirror training script)
    df['hour'] = df['time_ind'] % 24
    df['day'] = (df['time_ind'] // 24) % 7
    df['log_amount'] = np.log1p(df['amount'])
    df['src_delta'] = df['src_new_bal'] - df['src_bal']
    df['dst_delta'] = df['dst_new_bal'] - df['dst_bal']
    df['src_mismatch'] = (np.abs(df['src_delta'] + df['amount']) > 1e-6).astype(int)
    df['dst_mismatch'] = (np.abs(df['dst_delta'] - df['amount']) > 1e-6).fillna(False).astype(int)
    df['amt_over_srcbal'] = df['amount'] / (np.abs(df['src_bal']) + 1.0)
    df['amt_over_dstbal'] = df['amount'] / (np.abs(df['dst_bal']) + 1.0)

    proba = float(app.state.model.predict_proba(df)[:,1][0])
    pred = int(proba >= app.state.threshold)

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

    if pred == 1:
        insert_fraud(record)

    return {"prediction": pred, "proba": proba, "threshold": app.state.threshold, "persisted": bool(pred)}

@app.get("/frauds")
def frauds(limit: int = Query(100, ge=1, le=1000), status: str | None = None):
    return {"items": list_frauds(limit=limit, status=status)}

@app.post("/predict_debug")
def predict_debug(tx: Transaction):
    import pandas as pd, numpy as np, json, datetime as dt
    data = tx.model_dump()
    df = pd.DataFrame([data])

    df['hour'] = df['time_ind'] % 24
    df['day'] = (df['time_ind'] // 24) % 7
    df['log_amount'] = np.log1p(df['amount'])
    df['src_delta'] = df['src_new_bal'] - df['src_bal']
    df['dst_delta'] = df['dst_new_bal'] - df['dst_bal']
    df['src_mismatch'] = (np.abs(df['src_delta'] + df['amount']) > 1e-6).astype(int)
    df['dst_mismatch'] = (np.abs(df['dst_delta'] - df['amount']) > 1e-6).fillna(False).astype(int)
    df['amt_over_srcbal'] = df['amount'] / (np.abs(df['src_bal']) + 1.0)
    df['amt_over_dstbal'] = df['amount'] / (np.abs(df['dst_bal']) + 1.0)

    proba = float(app.state.model.predict_proba(df)[:,1][0])
    pred = int(proba >= app.state.threshold)
    return {"features": df.to_dict(orient="records")[0], "proba": proba, "threshold": app.state.threshold, "prediction": pred}