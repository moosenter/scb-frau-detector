import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.utils import compute_sample_weight
import joblib

valid_ratio = 0.2

NUM_COLS = [
    "amount","src_bal","src_new_bal","dst_bal","dst_new_bal",
    "is_flagged_fraud","hour","day","log_amount","src_delta","dst_delta",
    "src_mismatch","dst_mismatch","amt_over_srcbal","amt_over_dstbal"
]
CAT_COLS = ["transac_type"]
time_col = ['time_ind'][0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--artifacts_dir", type=str, required=True)
    ap.add_argument("--valid_ratio", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    art = Path(args.artifacts_dir); art.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)

    # Defensive clean: drop any accidental header rows and coerce target
    if 'is_fraud' in df.columns:
        mask_header = df['is_fraud'].astype(str).str.strip().str.lower().eq('is_fraud')
        if mask_header.any():
            df = df[~mask_header].copy()
    df['is_fraud'] = pd.to_numeric(df['is_fraud'], errors='coerce')
    df = df[df['is_fraud'].isin([0,1])].copy()
    df['is_fraud'] = df['is_fraud'].astype(int)

    # Ensure time column exists
    if time_col not in df.columns:
        raise ValueError(f"Time column '{time_col}' not found in data. Available: {list(df.columns)}")

    # Time-based split: sort by time_col ascending; take tail as validation
    df = df.sort_values(by=time_col, kind="mergesort").reset_index(drop=True)
    n = len(df)
    split_idx = int((1.0 - args.valid_ratio) * n)
    if split_idx <= 0 or split_idx >= n:
        raise ValueError(f"Invalid valid_ratio {args.valid_ratio}. It yields empty train or valid set.")

    train_df = df.iloc[:split_idx].copy()
    valid_df = df.iloc[split_idx:].copy()

    # Save splits to disk (defaults under ./data if not provided)
    args.train_out = str(Path(args.data).with_name("transactions_features_train.csv"))
    args.valid_out = str(Path(args.data).with_name("transactions_features_valid.csv"))

    train_df.to_csv(args.train_out, index=False)
    valid_df.to_csv(args.valid_out, index=False)

    # Prepare features/labels
    y_train = train_df['is_fraud'].astype(int).values
    X_train = train_df.drop(columns=['is_fraud'])
    y_valid = valid_df['is_fraud'].astype(int).values
    X_valid = valid_df.drop(columns=['is_fraud'])

    # y = df['is_fraud'].astype(int).values
    # X = df.drop(columns=['is_fraud'])
    # X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=args.valid_ratio, random_state=args.random_state, stratify=y)

    pre = ColumnTransformer([
        ("num", StandardScaler(with_mean=False), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])

    clf = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=300, early_stopping=True, random_state=args.random_state
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    w = compute_sample_weight(class_weight="balanced", y=y_train)
    pipe.fit(X_train, y_train, clf__sample_weight=w)

    proba = pipe.predict_proba(X_valid)[:,1]
    metrics = {
        "roc_auc": float(roc_auc_score(y_valid, proba)),
        "pr_auc": float(average_precision_score(y_valid, proba))
    }
    (art/'metrics.json').write_text(json.dumps(metrics, indent=2))
    joblib.dump(pipe, art/'model_pipeline.joblib')
    (art/'threshold.json').write_text(json.dumps({"threshold": 0.5}, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()