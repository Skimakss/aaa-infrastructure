import time
import requests
import numpy as np


URL = "http://127.0.0.1:8000/embed"
TEXT = "Привет мир. Это тестовый текст для замера latency inference service."
N_REQUESTS = 10
N_WARMUP = 10

def measure_one_request():
    start = time.perf_counter()
    response = requests.post(URL, json={"text": TEXT})
    response.raise_for_status()
    end = time.perf_counter()
    return end - start

if __name__ == "__main__":
    latencies = []
    for _ in range(N_WARMUP):
        measure_one_request()

    print("Warmup done")
    print(f"warmup_requests: {N_WARMUP}")
    print(f"measured_requests: {N_REQUESTS}")
    print("Benchmark results:")
    print(f"{'metric':<20} | {'value':>10}")
    print("-" * 33)

    for _ in range(N_REQUESTS):
        latency = measure_one_request()
        latencies.append(latency)
    
    latencies_ms = [latency * 1000 for latency in latencies]
    total_time = sum(latencies)
    print(f"{'min_ms':<20} | {min(latencies_ms):>10.2f}")
    print(f"{'max_ms':<20} | {max(latencies_ms):>10.2f}")
    print(f"{'mean_ms':<20} | {sum(latencies_ms) / len(latencies_ms):>10.2f}")

    print(f"{'p50_ms':<20} | {np.percentile(latencies_ms, 50):>10.2f}")
    print(f"{'p95_ms':<20} | {np.percentile(latencies_ms, 95):>10.2f}")
    print(f"{'p99_ms':<20} | {np.percentile(latencies_ms, 99):>10.2f}")

    print(f"{'throughput_rps':<20} | {len(latencies) / total_time:>10.2f}")
