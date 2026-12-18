"""Benchmark the public Worker sequentially. Modal credentials only read runner stats."""
import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

WORKER = "https://elan-fashion.alasgarovtimur.workers.dev"
PERSONAS = {"history": "Classic neutrals", "preferences": "Just browsing", "guest": "Guest"}


def now():
    return datetime.now(timezone.utc).isoformat()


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


def wait_for_zero(function):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        stats = function.get_current_stats()
        if not (stats.num_total_runners or stats.num_running_inputs or stats.backlog):
            return
        time.sleep(5)
    raise RuntimeError("No idle scale-to-zero window within 5 minutes")


def request(client, path, persona, version):
    start = time.perf_counter()
    response = client.get(path, params={"persona": PERSONAS[persona]})
    elapsed = (time.perf_counter() - start) * 1000
    data = response.raise_for_status().json()
    if not data.get("model_version") or (version and data["model_version"] != version):
        raise ValueError("Missing or changed model version")
    if path == "recommend":
        expected = "trending" if persona == "guest" else "reranked"
        if data["method"] != expected or len(set(data["product_ids"])) != 12:
            raise ValueError(f"Unexpected recommendation response for {persona}")
    return round(elapsed, 3), data


def paired_timings(result):
    if result["route"] != "shopper_tower" or result["fallback"] or result["candidate_count"] != 200:
        raise ValueError("Expected a personalized comparison on 200 candidates")
    retrieval = result["retrieval"]["latency_ms"]
    ranked = result["reranked"]["latency_ms"]
    if not 0 <= retrieval < ranked:
        raise ValueError("No positive measured neural reranking time")
    return [round(retrieval, 6), round(ranked, 6), round(ranked - retrieval, 6)]


def measure(client, function, version):
    wait_for_zero(function)
    started = now()
    cold, data = request(client, "recommend", "history", version)
    runners = function.get_current_stats().num_total_runners
    if runners != 1:
        raise RuntimeError("Unconfirmed cold start. Expected a transition from zero to one runner.")
    version = data["model_version"]
    warm = {name: [] for name in PERSONAS}
    pairs = []
    for _ in range(2):
        for name in PERSONAS:
            elapsed, _ = request(client, "recommend", name, version)
            warm[name].append(elapsed)
        _, result = request(client, "compare", "history", version)
        pairs.append(paired_timings(result))
    return dict(started_utc=started, model_version=version, runners_before=0, runners_after=runners,
                cold_ms=cold, warm_ms=warm, paired_ms=pairs)


def report(samples):
    versions = {s["model_version"] for s in samples}
    if len(versions) != 1 or any((s["runners_before"], s["runners_after"]) != (0, 1) for s in samples):
        raise ValueError("Inconsistent benchmark samples")
    pairs = [pair for sample in samples for pair in sample["paired_ms"]]
    overhead = {name: summarize(list(values), 0) for name, values in zip(
        ("retrieval_in_process", "reranked_in_process", "additional"), zip(*pairs)
    )}
    overhead["additional_avg_ms"] = overhead["additional"]["avg_ms"]
    return {
        "timestamp_utc": now(), "endpoint": WORKER + "/api/recommend",
        "model_version": versions.pop(), "concurrency": 1, "personas": PERSONAS,
        "method": "Sequential GETs using an established visitor session. Client wall time includes Worker, D1 and Modal. Linear percentile interpolation. Abort on request failure.",
        "cold_confirmation": "Classic neutrals after zero Modal runners, backlog and active inputs, verified one runner immediately after response. Natural scale-down.",
        "paired_columns": ["retrieval_ms", "reranked_ms", "difference_ms"],
        "overhead_method": "Paired server stage timings from /api/compare for Classic neutrals. Same 200 candidates. Excludes network and database.",
        "cold_start": summarize([s["cold_ms"] for s in samples], 0),
        "warm_requests": {name: summarize([t for s in samples for t in s["warm_ms"][name]], 0)
                          for name in PERSONAS},
        "reranking_overhead": overhead, "samples": samples,
    }


def main():
    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--resume", action="store_true", help="Reuse completed cycles from this run")
    args = parser.parse_args()
    if args.cycles < 2:
        parser.error("At least two cold starts are required")
    function = modal.Function.from_name("fashion-recsys-api", "fastapi_app")
    progress = Path("runs/worker_latency.json")
    progress.parent.mkdir(exist_ok=True)
    samples = json.loads(progress.read_text()) if args.resume else []
    with httpx.Client(base_url=WORKER + "/api/", timeout=90) as client:
        profile = client.get("profile").raise_for_status().json()
        if not {"Classic neutrals", "Just browsing"} <= set(profile["personas"]):
            raise RuntimeError("Missing demo shoppers")
        while len(samples) < args.cycles:
            sample = measure(client, function, samples[0]["model_version"] if samples else None)
            samples.append(sample)
            progress.write_text(json.dumps(samples, indent=2))
            print(f"{len(samples)}/{args.cycles} confirmed. Cold {sample['cold_ms']} ms", flush=True)
            if len(samples) < args.cycles:
                time.sleep(60)
    path = Path("report/production_latency.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report(samples), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
