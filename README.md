# SCB Fraud Detector

## What it is

An end-to-end fraud-detection system you can run locally: it ingests transactions, engineers features, trains a model, serves predictions via an API, and stores flagged cases for auditors.

## What it includes

- EDA & data checks: quick scripts/notebook to validate schema, class balance, and basic distributions.

- Feature engineering (chunked): adds hour/day, balance deltas, mismatch flags, and risk ratios without loading the full CSV in memory.

- Modeling: a scikit-learn Pipeline (preprocessing + HistGradientBoostingClassifier). Class imbalance handled with balanced weights.

- Cost-aware thresholding: picks the operating threshold by minimizing business cost (False Negative vs False Positive), configurable via CLI.

- Serving: FastAPI service with /predict, /frauds, /health. Writes predicted-fraud cases to a local SQLite DB (swappable to Postgres).

- Architecture: beginner-friendly, Kafka-first diagram and PNG showing producers → Kafka topics → fraud service → cases DB → auditor UI, with notes on latency, security, scaling, redundancy.

- Docker: image for the service; mounts model artifacts to run anywhere.

## How you use it

- Install deps (pip or conda).

- Put your dataset at data/transactions.csv.

- Run EDA → build features → train → evaluate (sets threshold).

- Start the API and test with provided curl examples.

- (Optional) run with Docker.

## Why it’s practical

- Memory-safe processing for large CSVs.

- Business-aligned decisions (cost-based threshold).

- Clear auditor workflow (stored cases, UI hook).

- Deployable and inspectable with simple, standard tools.
---

## 0) System Requirements

- Python **3.11** (recommended)
- macOS/Linux/Windows
- Disk: ~10 GB free (for features + artifacts)
- CPU OK (no GPU required)

> If you have Conda, use the Conda section below; otherwise use `pip` (recommended on macOS/Linux).

---

## 1) Get the code

Clone the repository, then `cd scb-fraud-detector`. Then download dataset from `https://scbpocseasta001stdsbx.z23.web.core.windows.net/` to place in `scb-fraud-detector/data`

## 2) Install dependencies
```bash
cd scb-fraud-detector
conda create -n fraud python==3.11
conda activate fraud
pip install -r requirements.txt
```

## 3) Prepare the dataset
Expected columns (header, case-sensitive)
```
time_ind, transac_type, amount,
src_acc, src_bal, src_new_bal,
dst_acc, dst_bal, dst_new_bal,
is_fraud, is_flagged_fraud
```
If your CSV has these columns with different names, rename them before continuing.

## 4) EDA & Data Quality (optional but recommended)
Lightweight checks (schema, nulls, class balance, plots). This only samples up to the given rows to be fast.
```
notebooks/EDA.ipynb
```
Artifacts:
./reports/eda_summary.json
./reports/hist_log_amount.png
./reports/fraud_by_type.png

### Goals of EDA (what you’re trying to learn)

- Data health: schema correctness, missing/invalid values, duplicate or inconsistent rows.

- Label reality: overall fraud rate, label noise, relation between is_flagged_fraud (rules) and is_fraud (ground truth).

- Signal scouting: which columns and combinations (e.g., balance mismatches, time-of-day, amount ratios) look predictive.

- Leakage & bias checks: anything that “cheats” (future info, IDs) or skews (per-account imbalances).

### What to examine (and how to interpret it)

1) Schema & nulls

Types/dtypes: Make sure numerics are numeric. Mixed types → clean upstream or coerce.

Missingness: Acceptable in dst_* for some types (e.g., when destination balances aren’t tracked); otherwise investigate.

Duplicates: If you have a transaction_id, check df.duplicated('transaction_id'); else, use composite keys (time_ind, src_acc, dst_acc, amount).

2) Label sanity

Fraud rate (is_fraud): Expect a very low base rate; log it (e.g., ~0.1–1%).

Rules vs. truth: P(is_fraud | is_flagged_fraud=1) should be higher than the base rate; if not, your rules are noisy and shouldn’t dominate.

3) Balance integrity (core fraud signal)

For transfers/cash-out, balances should obey:

`src_new_bal ≈ src_bal - amount`

`dst_new_bal ≈ dst_bal + amount`
Create mismatch flags:

`src_mismatch = abs((src_new_bal - src_bal) + amount) > ε`

`dst_mismatch = abs((dst_new_bal - dst_bal) - amount) > ε`
Interpretation: High mismatch rates in frauds (vs. non-frauds) = strong features.

4) Amount distribution (heavy tail)

Use log1p(amount); visualize hist_log_amount.

Fraud often clusters at higher amounts or at “round” values. Check quantiles by label:

```python
df.groupby('is_fraud')['amount'].quantile([.5,.9,.99])
```

Compute ratios:

`amt_over_srcbal = amount / (abs(src_bal) + 1)`

`amt_over_dstbal = amount / (abs(dst_bal) + 1)`
These often separate risky from normal transactions.

5) Categorical risk (transaction type)

Plot fraud_by_type.png.

Expect TRANSFER/CASH_OUT to carry more risk than, say, PAYMENT.

If any type has near-constant labels (almost all fraud or all not), watch out for leakage or data collection quirks.

6) Time patterns

`Derive hour = time_ind % 24, day = (time_ind // 24) % 7.`

Plot fraud rate by hour/day; off-hours spikes can be meaningful.

7) Correlations & interactions (quick pass)

Numeric–label correlation (point-biserial) or simple group gaps (means/medians by label).

Interactions to eyeball:

`transac_type × amount`

`src_mismatch × amount`

`is_flagged_fraud × amount`

8) Leakage traps

Do not include columns that are downstream of the fraud decision (e.g., a post-review status) or unique IDs that encode label-time info.

Ensure your train/valid split stratifies by account if you suspect per-account repetition (to avoid optimistic leakage). If many rows from the same src_acc, consider grouped splitting by account.

## 5) Feature Engineering (chunked)
This reads fraud_mock.csv in chunks and writes transactions_features.csv from scratch.

Always show details
```bash
# NOTE: This command overwrites the output file if it exists.
rm -f ./data/transactions_features.csv 2>/dev/null || del .\\data\\transactions_features.csv 2>nul
python scripts/build_features.py --data ./data/fraud_mock.csv --out ./data/transactions_features.csv --chunksize 500000
```
What it creates:

- Adds time features (hour/day), amount transforms, balance deltas

- Flags mismatches between balances and amount

- Creates ratios (amount over balances)

## 6) Train the Model

```bash
python scripts/train.py --data ./data/transactions_features.csv --artifacts_dir ./artifacts --valid_ratio 0.2
```
Outputs:

- ./artifacts/model_pipeline.joblib — full sklearn pipeline (preprocess + classifier)

- ./artifacts/metrics.json — ROC AUC and PR AUC on validation

- ./artifacts/threshold.json — initially {"threshold": 0.5} (next step will set it via business cost)
- 
## 7) Choose the Operating Threshold (business cost)
Pick a threshold that minimizes expected business cost (False Negative cost vs False Positive cost). Adjust the numbers to your reality.

```bash
python scripts/evaluate.py --data ./data/transactions_features_valid.csv --artifacts_dir ./artifacts --fn_cost 5000 --fp_cost 50
```

Outputs:

- ./artifacts/threshold.json updated with the chosen threshold

- ./artifacts/metrics.json updated with ROC/PR and the chosen operating point

Tip: sweep a few values of --fn_cost (e.g., 1,000 → 50,000) to see how the threshold moves. Higher FN cost → lower threshold → more recall.

## 8) Start the API Service (FastAPI)
```bash
uvicorn service.app:app --host 0.0.0.0 --port 8000
```
Health checks
```bash
curl -s http://localhost:8000/health
```

## 9) Test the Endpoints
9.1 Minimal “normal” transaction (likely not fraud)
```bash
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "time_ind": 123,
  "transac_type": "CASH_OUT",
  "amount": 250000,
  "src_acc": "C123",
  "src_bal": 900000,
  "src_new_bal": 650000,
  "dst_acc": "D987",
  "dst_bal": 10000,
  "dst_new_bal": 260000,
  "is_flagged_fraud": 0
}'
```
9.2 Clearly fraudulent example (should flag)
```bash
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "time_ind": 3,             
  "transac_type": "CASH_OUT",
  "amount": 181.0,        
  "src_acc": "acc4182296",
  "src_bal": 181.0,  
  "src_new_bal": 0.0,     
  "dst_acc": "acc1221153",
  "dst_bal": 21182.0,
  "dst_new_bal": 0.0,  
  "is_flagged_fraud": 0
}'
```
9.3 View stored cases predicted as fraud
```bash
curl -s "http://localhost:8000/frauds?limit=50&status=new"
```
9.4 For unittest call the following
```bash
pytest
```

9.5 Load test
```bash
python service/load_test.py \
  --data data/transactions_features_valid.csv \
  --url http://localhost:8000/predict \
  --requests 1000 \
  --concurrency 20
```
example output suppose to be
```json
{
  "requests": 1000,
  "ok": 1000,
  "errors": 0,
  "status_counts": {
    "200": 1000
  },
  "latency_ms": {
    "avg": 160.61090154499834,
    "p50": 150.98779199979617,
    "p90": 229.02804099794594,
    "p95": 269.3860420004057,
    "p99": 345.81570899899816
  },
  "quality": {
    "confusion_matrix": {
      "tp": 0,
      "fp": 0,
      "tn": 1000,
      "fn": 0
    },
    "precision": null,
    "recall": null,
    "f1": null
  }
}
```

## 10) Docker (optional)
Build and run:
```bash
docker build -t scb-fraud-api -f infra/Dockerfile .
docker run --rm -it -p 8000:8000 \
  -v $(pwd)/artifacts:/app/artifacts \
  -v $(pwd)/service:/app/service \
  scb-fraud-api
```
Make sure ./artifacts/model_pipeline.joblib and ./artifacts/threshold.json exist before running the image (train/evaluate first).

## 11) Architecture Overview
Diagrams:

![alt text](infra/architecture.png)
![alt text](reports/simple_diagra.png)

Flow
Producers → Kafka topics → Fraud Detection Service (Parser → Feature Builder → Model Serving) → Fraud Cases DB (Postgres) → Auditor UI.

Topics

- tx.raw: landing zone for incoming events

- tx.parsed: validated and canonicalized events

- tx.features: current/windowed features for scoring

- tx.predictions: model outputs (probability + label)

- tx.dlq: dead-letter queue for bad records

Considerations

Latency: sub-100ms end-to-end on CPU for typical payloads

Security: mTLS; Kafka SASL_SSL + ACLs; column-level encryption for PII at rest

Scaling: more Kafka partitions; horizontal pods for Parser/Featurer/Scorer

Redundancy: replication factor 3 on topics; HA for consumers; canary deploys for new models

Ops: monitor consumer lag, DLQ rate, PR-AUC/recall trend, and business KPIs (chargeback rate)

## 12) Business Recommendations

Operate by cost: set --fn_cost and --fp_cost to reflect your real economics. If loss scales with amount, consider amount-weighted FN cost (see comments in scripts/evaluate.py to extend).

Tiered handling by probability:

`p >= 0.90`: auto-block or immediate hold

`0.60 ≤ p < 0.90`: escalate to human review

`0.50 ≤ p < 0.60`: sample or add rules

Capacity check: ensure alerts/day at your threshold fit analyst capacity; raise threshold or apply rules for low-amount noise.

Feedback loop: add an auditor label topic (e.g., tx.feedback) and retrain periodically with real outcomes.

Calibration: if probabilities are too compressed, calibrate (CalibratedClassifierCV) for better operating point selection.

## 13) Troubleshooting (read this if anything fails)

### Problem: ValueError: invalid literal for int() with base 10: 'is_fraud' during training
Cause: A header row was appended into the CSV (duplicate header).
Fix:

Always show details
```bash
rm -f ./data/transactions_features.csv
python scripts/build_features.py --data ./data/transactions.csv --out ./data/transactions_features.csv --chunksize 500000
python scripts/train.py --data ./data/transactions_features.csv --artifacts_dir ./artifacts
```


### Problem: API says “Model not found” or “Threshold not found”
Fix: Re-run 6 and 7. Then restart the API. Verify:

Always show details
```bash
curl -s http://localhost:8000/health    # shows {"status":"ok","threshold": ...}
```

### Problem: Model never predicts fraud in tests
Checklist:

Confirm the API has the latest artifacts (model + threshold) you just wrote.

Try the “clearly fraudulent” payload above.

Lower the threshold temporarily to validate the path:

Always show details
```bash
echo '{"threshold": 0.25}' > artifacts/threshold.json
```
restart the API and curl /health to confirm


Ensure features at serving match training (src_mismatch, dst_mismatch, ratios, etc.).

### Problem: DtypeWarning: mixed types when reading CSV
Fix: It’s harmless but indicates a stray row. Rebuild features as above; or coerce numerics in train.py.
