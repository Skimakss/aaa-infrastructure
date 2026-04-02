import json
import time

import numpy as np
import psutil
import requests


URL = "http://127.0.0.1:8000/embed"
TEXT = "Привет мир. Это тестовый текст для замера latency inference service."
N_REQUESTS = 100
N_WARMUP = 10


def get_uvicorn_memory_mb():
    for proc in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        cmdline = proc.info.get("cmdline") or []
        if any("uvicorn" in part for part in cmdline):
            rss = proc.info["memory_info"].rss
            return rss / (1024 * 1024)
    return None


def measure_one_request():
    start = time.perf_counter()
    response = requests.post(URL, json={"text": TEXT})
    response.raise_for_status()
    data = response.json()
    end = time.perf_counter()

    return end - start, data["inference_time_ms"]


if __name__ == "__main__":
    latencies = []
    inference_times_ms = []

    for _ in range(N_WARMUP):
        measure_one_request()

    print("Warmup done")
    print(f"warmup_requests: {N_WARMUP}")
    print(f"measured_requests: {N_REQUESTS}")
    print("Benchmark results:")
    print(f"{'metric':<30} | {'value':>10}")
    print("-" * 43)

    for _ in range(N_REQUESTS):
        latency, inference_time_ms = measure_one_request()
        latencies.append(latency)
        inference_times_ms.append(inference_time_ms)

    latencies_ms = [latency * 1000 for latency in latencies]
    total_time = sum(latencies)
    service_memory_mb = get_uvicorn_memory_mb()

    metrics = {
        "warmup_requests": N_WARMUP,
        "measured_requests": N_REQUESTS,
        "min_ms": min(latencies_ms),
        "max_ms": max(latencies_ms),
        "mean_ms": sum(latencies_ms) / len(latencies_ms),
        "p50_ms": np.percentile(latencies_ms, 50),
        "p95_ms": np.percentile(latencies_ms, 95),
        "p99_ms": np.percentile(latencies_ms, 99),
        "throughput_rps": len(latencies) / total_time,
        "mean_inference_time_ms": sum(inference_times_ms) / len(inference_times_ms),
        "p95_inference_time_ms": np.percentile(inference_times_ms, 95),
        "service_memory_mb": service_memory_mb,
    }

    for metric_name, value in metrics.items():
        if isinstance(value, int):
            print(f"{metric_name:<30} | {value:>10}")
        else:
            print(f"{metric_name:<30} | {value:>10.2f}")

    with open("benchmark/results.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)