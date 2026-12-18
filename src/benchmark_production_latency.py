import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

API_URL = os.getenv(
    "MODAL_API_URL",
    "https://parvinsalahov--fashion-recsys-api-fastapi-app.us-east.modal.run",
).rstrip("/")
API_KEY = os.getenv("INFERENCE_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY, "Content-Type": "application/json"}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 2)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def summarize(latencies_ms: list[float], errors: int) -> dict:
    return {
        "n_requests": len(latencies_ms),
        "errors": errors,
        "avg_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "min_ms": round(min(latencies_ms), 2) if latencies_ms else 0.0,
        "max_ms": round(max(latencies_ms), 2) if latencies_ms else 0.0,
    }


def timed_post(client: httpx.Client, path: str, payload: dict) -> tuple[float | None, dict | None]:
    t0 = time.perf_counter()
    try:
        r = client.post(f"{API_URL}{path}", headers=HEADERS, json=payload, timeout=60.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            return None, None
        return elapsed_ms, r.json()
    except Exception:
        return None, None


def main():
    if not API_KEY:
        raise SystemExit("ERROR: Set INFERENCE_API_KEY environment variable first!")

    payloads = {
        "guest": {"history_ids": [], "favorite_ids": [], "styles": [], "top_k": 12, "mode": "retrieval"},
        "history": {"history_ids": ["1001001", "1001003", "1001005"], "favorite_ids": [], "styles": [], "top_k": 12, "mode": "retrieval"},
        "preferences": {"history_ids": [], "favorite_ids": ["1001007"], "styles": ["Classic"], "top_k": 12, "mode": "retrieval"},
    }

    with httpx.Client() as client:
        # 1. Cold start (ilk sorğu - servis yatmışsa bu cold start-ı ölçür)
        print("Measuring first request (cold start if Modal scaled to zero)...")
        cold_ms, _ = timed_post(client, "/recommend", payloads["guest"])
        print(f"  First request: {cold_ms:.2f} ms" if cold_ms else "  First request failed")

        # 2. Warmup
        print("Warming up (5 requests)...")
        for _ in range(5):
            timed_post(client, "/recommend", payloads["history"])

        # 3. Warm requests
        results = {}
        n_warm = 30
        for name, body in payloads.items():
            lats, errs = [], 0
            print(f"Benchmarking warm '{name}' ({n_warm} requests)...")
            for _ in range(n_warm):
                ms, _ = timed_post(client, "/recommend", body)
                if ms is None:
                    errs += 1
                else:
                    lats.append(ms)
            results[name] = summarize(lats, errs)

        # 4. Compare endpoint (retrieval vs reranked əlavə xərci)
        ret_lats, rerank_lats, errs = [], [], 0
        print(f"Benchmarking /compare retrieval vs reranked ({n_warm} requests)...")
        for _ in range(n_warm):
            ms, data = timed_post(client, "/compare", payloads["history"])
            if ms is None or not data:
                errs += 1
                continue
            ret_lats.append(float(data["retrieval"]["latency_ms"]))
            rerank_lats.append(float(data["reranked"]["latency_ms"]))

        ret_summary = summarize(ret_lats, errs)
        rerank_summary = summarize(rerank_lats, errs)
        overhead_ms = round(rerank_summary["avg_ms"] - ret_summary["avg_ms"], 2)

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": API_URL,
        "model_version": "synthetic-v1",
        "cold_start": {
            "first_request_ms": round(cold_ms, 2) if cold_ms is not None else None,
            "note": "Reflects a true Modal cold start only if the container was scaled to zero before running.",
        },
        "warm_requests": results,
        "reranking_overhead": {
            "retrieval_in_process": ret_summary,
            "reranked_in_process": rerank_summary,
            "additional_avg_ms": overhead_ms,
        },
    }

    out_path = Path("report/production_latency.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()