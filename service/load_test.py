import argparse
import asyncio
import csv
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import aiohttp
def row_to_payload(row: Dict[str, str]) -> Dict[str, Any]:
    return {
        "time_ind": int(float(row["time_ind"])),
        "transac_type": str(row["transac_type"]),
        "amount": float(row["amount"]),
        "src_acc": str(row["src_acc"]),
        "src_bal": float(row["src_bal"]),
        "src_new_bal": float(row["src_new_bal"]),
        "dst_acc": str(row["dst_acc"]),
        "dst_bal": float(row["dst_bal"]) if row.get("dst_bal") not in ("", None) else 0.0,
        "dst_new_bal": float(row["dst_new_bal"]) if row.get("dst_new_bal") not in ("", None) else 0.0,
        "is_flagged_fraud": int(float(row.get("is_flagged_fraud", 0)))
    }

async def worker(name: str, session: aiohttp.ClientSession, url: str, queue: asyncio.Queue, results: List[Dict[str, Any]]):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            break
        idx, row = item
        payload = row_to_payload(row)
        label = int(float(row.get("is_fraud", 0))) if "is_fraud" in row and row["is_fraud"] != "" else None

        t0 = time.perf_counter()
        status = None
        ok = False
        pred = None
        proba = None
        warning = None
        try:
            async with session.post(url, json=payload, timeout=15) as resp:
                status = resp.status
                data = await resp.json()
                ok = (status == 200)
                pred = data.get("prediction")
                proba = data.get("proba")
                warning = data.get("warning")
        except Exception as e:
            warning = f"request_error:{e!r}"
        t1 = time.perf_counter()

        results.append({
            "idx": idx,
            "latency_ms": (t1 - t0) * 1000.0,
            "status": status,
            "ok": ok,
            "prediction": pred,
            "proba": proba,
            "label": label,
            "warning": warning
        })
        queue.task_done()

async def rate_controller(rate: float, n: int, queue: asyncio.Queue, rows: List[Dict[str, str]]):
    """
    Enqueue n items with target average rate (requests/second). Cycles through rows if n > len(rows).
    """
    if rate <= 0:
        # enqueue as fast as possible
        for i in range(n):
            row = rows[i % len(rows)]
            await queue.put((i, row))
        return

    period = 1.0 / rate
    next_time = time.perf_counter()
    for i in range(n):
        row = rows[i % len(rows)]
        await queue.put((i, row))
        next_time += period
        now = time.perf_counter()
        delay = next_time - now
        if delay > 0:
            await asyncio.sleep(delay)

def percentiles(xs: List[float], ps=(50, 90, 95, 99)) -> Dict[str, float]:
    if not xs:
        return {f"p{p}": None for p in ps}
    xs_sorted = sorted(xs)
    out = {}
    for p in ps:
        k = int(round((p / 100.0) * (len(xs_sorted) - 1)))
        out[f"p{p}"] = xs_sorted[k]
    return out

def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    lat = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]
    ok = sum(1 for r in results if r.get("ok"))
    err = len(results) - ok
    status_counts: Dict[str, int] = {}
    for r in results:
        s = str(r.get("status"))
        status_counts[s] = status_counts.get(s, 0) + 1

    # Quality (if labels available)
    has_labels = any(r.get("label") is not None for r in results)
    cm = None
    prec = rec = f1 = None
    if has_labels:
        tp = fp = tn = fn = 0
        for r in results:
            y = r.get("label")
            yhat = r.get("prediction")
            if y is None or yhat not in (0,1):
                continue
            if y == 1 and yhat == 1: tp += 1
            elif y == 0 and yhat == 1: fp += 1
            elif y == 0 and yhat == 0: tn += 1
            elif y == 1 and yhat == 0: fn += 1
        cm = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec  = tp / (tp + fn) if (tp + fn) > 0 else None
        f1   = (2 * prec * rec / (prec + rec)) if (prec and rec and (prec+rec)>0) else None

    ptiles = percentiles(lat)
    return {
        "requests": len(results),
        "ok": ok,
        "errors": err,
        "status_counts": status_counts,
        "latency_ms": {
            "avg": (sum(lat) / len(lat)) if lat else None,
            **ptiles
        },
        "quality": {
            "confusion_matrix": cm,
            "precision": prec,
            "recall": rec,
            "f1": f1
        } if has_labels else None
    }

async def main_async(args):
    # Load rows
    src = Path(args.data)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run scripts/train.py first to create validation CSV.")
    rows: List[Dict[str, str]] = []
    with src.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            rows.append(row)
            if args.max_rows and len(rows) >= args.max_rows:
                break
    if not rows:
        raise RuntimeError("No rows loaded from validation CSV.")

    queue: asyncio.Queue = asyncio.Queue()
    results: List[Dict[str, Any]] = []

    timeout = aiohttp.ClientTimeout(total=30)
    connector = aiohttp.TCPConnector(limit_per_host=args.concurrency)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # Launch workers
        workers = [asyncio.create_task(worker(f"w{i}", session, args.url, queue, results)) for i in range(args.concurrency)]
        # Enqueue with rate control
        await rate_controller(rate=args.rate, n=args.requests, queue=queue, rows=rows)
        # Signal shutdown
        for _ in workers:
            await queue.put(None)
        await queue.join()
        for w in workers:
            await w

    summary = summarize(results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "loadtest_summary.json").write_text(json.dumps(summary, indent=2))
    # Write a small sample of results for inspection
    import itertools
    sample = list(itertools.islice(results, 0, min(200, len(results))))
    (out_dir / "loadtest_samples.json").write_text(json.dumps(sample, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"Saved summary to: {out_dir / 'loadtest_summary.json'}")

def parse_args():
    ap = argparse.ArgumentParser(description="Replay validation CSV against /predict for load testing.")
    ap.add_argument("--data", type=str, default="data/transactions_features_valid.csv", help="Validation CSV path")
    ap.add_argument("--url", type=str, default="http://localhost:8000/predict", help="Predict endpoint URL")
    ap.add_argument("--requests", type=int, default=1000, help="Total requests to send")
    ap.add_argument("--concurrency", type=int, default=20, help="Concurrent workers")
    ap.add_argument("--rate", type=float, default=0.0, help="Target requests per second (0 = as fast as possible)")
    ap.add_argument("--max_rows", type=int, default=0, help="Max rows to load from CSV (0 = all)")
    ap.add_argument("--out_dir", type=str, default="artifacts", help="Where to write load test outputs")
    return ap.parse_args()

def main():
    args = parse_args()
    asyncio.run(main_async(args))

if __name__ == "__main__":
    main()