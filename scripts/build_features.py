import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

COLS = [
    "time_ind","transac_type","amount",
    "src_acc","src_bal","src_new_bal",
    "dst_acc","dst_bal","dst_new_bal",
    "is_fraud","is_flagged_fraud"
]

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['hour'] = df['time_ind'] % 24
    df['day'] = (df['time_ind']//24) % 7
    df['log_amount'] = np.log1p(df['amount'])
    df['src_delta'] = df['src_new_bal'] - df['src_bal']
    df['dst_delta'] = df['dst_new_bal'] - df['dst_bal']
    df['src_mismatch'] = (np.abs(df['src_delta'] + df['amount']) > 1e-6).astype(int)
    df['dst_mismatch'] = (np.abs(df['dst_delta'] - df['amount']) > 1e-6).fillna(False).astype(int)
    df['amt_over_srcbal'] = df['amount'] / (np.abs(df['src_bal']) + 1.0)
    df['amt_over_dstbal'] = df['amount'] / (np.abs(df['dst_bal']) + 1.0)
    keep = [
        "time_ind","transac_type","amount",
        "src_acc","src_bal","src_new_bal",
        "dst_acc","dst_bal","dst_new_bal",
        "is_flagged_fraud","is_fraud",
        "hour","day","log_amount","src_delta","dst_delta",
        "src_mismatch","dst_mismatch","amt_over_srcbal","amt_over_dstbal"
    ]
    return df[keep]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--chunksize", type=int, default=500000)
    args = ap.parse_args()

    out_path = Path(args.out)
    header_written = False
    with pd.read_csv(args.data, chunksize=args.chunksize, usecols=COLS) as reader:
        for chunk in tqdm(reader, desc="Building features"):
            feats = engineer(chunk)
            feats.to_csv(out_path, index=False, mode='a', header=not header_written)
            header_written = True

if __name__ == "__main__":
    main()