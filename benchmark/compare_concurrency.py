import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

import multiply_pb2
import multiply_pb2_grpc

# --- Configuration & Directory Setup ---
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "benchmark_report"
RAW_RESULTS_PATH = OUTPUT_DIR / "raw_results.csv"
SUMMARY_RESULTS_PATH = OUTPUT_DIR / "summary_results.csv"

# Core benchmark scales (we measure varying concurrency now)
WORKER_COUNTS = [10, 50, 100, 500, 1000]
FIXED_REQUESTS_PER_TEST = 5000
DEFAULT_REPEATS = 3
WARMUP_REQUESTS = 20

REST_URL = "http://localhost:8000/chat"
GRPC_TARGET = "localhost:50051"
REQUEST_MESSAGE = "hi"
REQUEST_TIMEOUT_SECONDS = 30

# --- Step 1 & 2: Optimized REST Client with Connection Pooling ---
session = requests.Session()
# Configure pool sizes to handle maximum anticipated worker concurrency
# without exhausting local ephemeral sockets
adapter = HTTPAdapter(pool_connections=1000, pool_maxsize=1000)
session.mount("http://", adapter)
session.mount("https://", adapter)


def rest_request(_):
    start = time.perf_counter()
    try:
        # Use the optimized global session instead of raw requests.post
        response = session.post(
            REST_URL,
            json={"message": REQUEST_MESSAGE},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        latency = time.perf_counter() - start
        success = response.status_code == 200
        error = "" if success else f"HTTP {response.status_code}"
        return latency, success, error
    except Exception as exc:
        return None, False, type(exc).__name__


def grpc_request(stub, _):
    start = time.perf_counter()
    try:
        request = multiply_pb2.ChatRequest(message=REQUEST_MESSAGE)
        responses = stub.Chat(request, timeout=REQUEST_TIMEOUT_SECONDS)

        for _response in responses:
            pass

        latency = time.perf_counter() - start
        return latency, True, ""
    except Exception as exc:
        return None, False, type(exc).__name__


# --- Statistical Metrics Processing ---
def calculate_metrics(request_results, total_time):
    successful_latencies = [
        latency
        for latency, success, _error in request_results
        if success and latency is not None
    ]
    success_count = len(successful_latencies)
    failure_count = len(request_results) - success_count

    if not request_results:
        success_rate = 0
        error_rate = 0
    else:
        success_rate = (success_count / len(request_results)) * 100
        error_rate = (failure_count / len(request_results)) * 100

    if success_count == 0:
        return {
            "total_time": total_time,
            "avg_latency": 0,
            "throughput": 0,
            "p95_latency": 0,
            "success_count": success_count,
            "failure_count": failure_count,
            "success_rate": success_rate,
            "error_rate": error_rate,
            "errors": summarize_errors(request_results),
        }

    return {
        "total_time": total_time,
        "avg_latency": float(np.mean(successful_latencies)),
        "throughput": success_count / total_time if total_time > 0 else 0,
        "p95_latency": float(np.percentile(successful_latencies, 95)),
        "success_count": success_count,
        "failure_count": failure_count,
        "success_rate": success_rate,
        "error_rate": error_rate,
        "errors": summarize_errors(request_results),
    }


def summarize_errors(request_results):
    errors = {}
    for _latency, success, error in request_results:
        if success or not error:
            continue
        errors[error] = errors.get(error, 0) + 1

    if not errors:
        return ""

    return "; ".join(f"{error}: {count}" for error, count in sorted(errors.items()))


# --- Test Orchestration Framework ---
def run_rest_benchmark(total_requests, workers):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        request_results = list(executor.map(rest_request, range(total_requests)))

    return calculate_metrics(request_results, time.perf_counter() - start)


def run_grpc_benchmark(stub, total_requests, workers):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        request_results = list(
            executor.map(lambda item: grpc_request(stub, item), range(total_requests))
        )

    return calculate_metrics(request_results, time.perf_counter() - start)


def warmup(stub, workers):
    warmup_count = min(WARMUP_REQUESTS, workers)
    print(f"Warmup: {warmup_count} requests per protocol")
    run_rest_benchmark(warmup_count, workers)
    run_grpc_benchmark(stub, warmup_count, workers)


def run_benchmarks(worker_counts, repeats):
    channel = grpc.insecure_channel(GRPC_TARGET)
    stub = multiply_pb2_grpc.ChatBotStub(channel)

    warmup(stub, max(worker_counts))

    rows = []
    # Loop over worker counts (concurrency changes) instead of total requests
    for workers_count in worker_counts:
        for repeat in range(1, repeats + 1):
            print(
                f"Running repeat {repeat}/{repeats}: "
                f"workers (concurrency)={workers_count}, total_requests={FIXED_REQUESTS_PER_TEST}"
            )

            protocol_order = ["REST", "gRPC"]
            if repeat % 2 == 0:
                protocol_order.reverse()

            for protocol in protocol_order:
                if protocol == "REST":
                    metrics = run_rest_benchmark(FIXED_REQUESTS_PER_TEST, workers_count)
                else:
                    metrics = run_grpc_benchmark(
                        stub, FIXED_REQUESTS_PER_TEST, workers_count
                    )

                rows.append(
                    {
                        "protocol": protocol,
                        "requests": FIXED_REQUESTS_PER_TEST,
                        "workers": workers_count,
                        "repeat": repeat,
                        **metrics,
                    }
                )

    channel.close()
    return pd.DataFrame(rows)


# --- Step 5: Aggregation and Summary Calculation ---
def build_summary(raw_df):
    metric_columns = [
        "total_time",
        "avg_latency",
        "throughput",
        "p95_latency",
        "success_rate",
        "error_rate",
    ]
    summary = (
        raw_df.groupby(["workers", "requests", "protocol"], as_index=False)[
            metric_columns
        ]
        .median()
        .sort_values(["workers", "protocol"])
    )

    rest = summary[summary["protocol"] == "REST"].set_index(["workers", "requests"])
    grpc_df = summary[summary["protocol"] == "gRPC"].set_index(["workers", "requests"])

    comparison = pd.DataFrame(index=rest.index)
    comparison["rest_total_time"] = rest["total_time"]
    comparison["grpc_total_time"] = grpc_df["total_time"]
    comparison["rest_avg_latency"] = rest["avg_latency"]
    comparison["grpc_avg_latency"] = grpc_df["avg_latency"]
    comparison["rest_throughput"] = rest["throughput"]
    comparison["grpc_throughput"] = grpc_df["throughput"]
    comparison["rest_p95_latency"] = rest["p95_latency"]
    comparison["grpc_p95_latency"] = grpc_df["p95_latency"]
    comparison["rest_success_rate"] = rest["success_rate"]
    comparison["grpc_success_rate"] = grpc_df["success_rate"]

    comparison["total_time_speedup"] = safe_divide(
        comparison["rest_total_time"], comparison["grpc_total_time"]
    )
    comparison["throughput_gain"] = safe_divide(
        comparison["grpc_throughput"], comparison["rest_throughput"]
    )
    comparison["p95_latency_reduction_percent"] = (
        safe_divide(
            comparison["rest_p95_latency"] - comparison["grpc_p95_latency"],
            comparison["rest_p95_latency"],
        )
        * 100
    )

    return comparison.reset_index()


def safe_divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator.to_numpy() != 0,
    )


# --- Step 5: Data Visualization Layer ---
def save_metric_chart(df, rest_column, grpc_column, ylabel, title, filename):
    plt.figure(figsize=(10, 6))
    # Changed mapping from df["requests"] to df["workers"]
    plt.plot(df["workers"], df[rest_column], marker="o", linewidth=2.5, label="REST")
    plt.plot(df["workers"], df[grpc_column], marker="o", linewidth=2.5, label="gRPC")
    plt.xlabel("Concurrency (Concurrent Workers)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close()


def save_stakeholder_summary_chart(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].bar(df["workers"].astype(str), df["total_time_speedup"], color="#2563eb")
    axes[0].axhline(1, color="#4b5563", linewidth=1)
    axes[0].set_title("Total Time Speedup")
    axes[0].set_ylabel("REST time / gRPC time")

    axes[1].bar(df["workers"].astype(str), df["throughput_gain"], color="#16a34a")
    axes[1].axhline(1, color="#4b5563", linewidth=1)
    axes[1].set_title("Throughput Gain")
    axes[1].set_ylabel("gRPC RPS / REST RPS")

    axes[2].bar(
        df["workers"].astype(str),
        df["p95_latency_reduction_percent"],
        color="#ea580c",
    )
    axes[2].axhline(0, color="#4b5563", linewidth=1)
    axes[2].set_title("P95 Latency Reduction")
    axes[2].set_ylabel("Percent lower than REST")

    for axis in axes:
        axis.set_xlabel("Concurrency (Workers)")
        axis.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "REST vs gRPC Benchmark Summary (By Concurrency)",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "stakeholder_summary.png", dpi=180)
    plt.close(fig)


def save_charts(summary_df):
    save_metric_chart(
        summary_df,
        "rest_total_time",
        "grpc_total_time",
        "Total Time (sec)",
        "REST vs gRPC - Total Time",
        "total_time.png",
    )
    save_metric_chart(
        summary_df,
        "rest_avg_latency",
        "grpc_avg_latency",
        "Average Latency (sec)",
        "REST vs gRPC - Average Latency",
        "average_latency.png",
    )
    save_metric_chart(
        summary_df,
        "rest_throughput",
        "grpc_throughput",
        "Requests Per Second",
        "REST vs gRPC - Throughput",
        "throughput.png",
    )
    save_metric_chart(
        summary_df,
        "rest_p95_latency",
        "grpc_p95_latency",
        "P95 Latency (sec)",
        "REST vs gRPC - P95 Latency",
        "p95_latency.png",
    )
    save_stakeholder_summary_chart(summary_df)


# --- Step 6: Command Line Interface & Main Runner ---
def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark REST and gRPC chatbot endpoints across concurrency levels."
    )
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=WORKER_COUNTS,
        help="Space separated worker counts to benchmark, for example: --workers 10 50 100 250",
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    return parser.parse_args()


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    raw_df = run_benchmarks(args.workers, args.repeats)
    summary_df = build_summary(raw_df)

    raw_df.to_csv(RAW_RESULTS_PATH, index=False)
    summary_df.to_csv(SUMMARY_RESULTS_PATH, index=False)
    save_charts(summary_df)

    print("\nFinal stakeholder summary (Sorted by Concurrency Load):")
    print(
        summary_df[
            [
                "workers",
                "requests",
                "total_time_speedup",
                "throughput_gain",
                "p95_latency_reduction_percent",
                "rest_success_rate",
                "grpc_success_rate",
            ]
        ].round(2)
    )
    print(f"\nSaved raw results: {RAW_RESULTS_PATH}")
    print(f"Saved summary results: {SUMMARY_RESULTS_PATH}")
    print(f"Saved charts in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
