import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, confusion_matrix, roc_auc_score, average_precision_score, f1_score
from tqdm import tqdm 

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--artifacts_dir", type=str, required=True)
    ap.add_argument("--fn_cost", type=float, default=5000.0)
    ap.add_argument("--fp_cost", type=float, default=50.0)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    art = Path(args.artifacts_dir)
    pipe = joblib.load(art/'model_pipeline.joblib')

    df = pd.read_csv(args.data)
    y = df['is_fraud'].astype(int).values
    X = df.drop(columns=['is_fraud'])
    _, X_valid, _, y_valid = train_test_split(X, y, test_size=0.2, random_state=args.random_state, stratify=y)
    proba = pipe.predict_proba(X_valid)[:,1]

    roc = roc_auc_score(y_valid, proba)
    pr  = average_precision_score(y_valid, proba)

    prec, rec, thr = precision_recall_curve(y_valid, proba)
    thr = np.append(thr, 1.0)

    best = {"threshold":0.5, "expected_cost":float('inf'), "precision":0.0, "recall":0.0, "f1":0.0}
    for t in tqdm(thr):
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_valid, pred).ravel()
        cost = args.fn_cost * fn + args.fp_cost * fp
        if cost < best["expected_cost"]:
            best.update({
                "threshold": float(t),
                "expected_cost": float(cost),
                "precision": float(tp/(tp+fp)) if (tp+fp)>0 else 0.0,
                "recall": float(tp/(tp+fn)) if (tp+fn)>0 else 0.0,
                "f1": float(f1_score(y_valid, pred)) if (tp+fp)>0 and (tp+fn)>0 else 0.0
            })

    metrics = {"roc_auc": float(roc), "pr_auc": float(pr), "chosen_threshold": best}
    (art/'metrics.json').write_text(json.dumps(metrics, indent=2))
    (art/'threshold.json').write_text(json.dumps({"threshold": best["threshold"]}, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()