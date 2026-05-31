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
OUTPUT_DIR = BASE_DIR / "payload_benchmark_report_all_combination"
RAW_RESULTS_PATH = OUTPUT_DIR / "payload_raw_results.csv"
SUMMARY_RESULTS_PATH = OUTPUT_DIR / "payload_summary_results.csv"

# Concurrency and Payload Matrices
WORKER_COUNTS = [50, 100, 250]  # Focus on high-concurrency stress points
PAYLOAD_SIZES_KB = [2, 50, 500]  # Small (2KB), Medium (50KB), Large (500KB)
FIXED_REQUESTS_PER_TEST = 1000  # Baseline requests per matrix item
DEFAULT_REPEATS = 2
WARMUP_REQUESTS = 20

REST_URL = "http://localhost:8000/chat"
GRPC_TARGET = "localhost:50051"
REQUEST_TIMEOUT_SECONDS = 30

# --- REST Client Initialization with Connection Pooling ---
session = requests.Session()
adapter = HTTPAdapter(pool_connections=1000, pool_maxsize=1000)
session.mount("http://", adapter)
session.mount("https://", adapter)


def rest_request(payload_text):
    start = time.perf_counter()
    try:
        response = session.post(
            REST_URL,
            json={"message": payload_text},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        latency = time.perf_counter() - start
        success = response.status_code == 200
        error = "" if success else f"HTTP {response.status_code}"
        return latency, success, error
    except Exception as exc:
        return None, False, type(exc).__name__


def grpc_request(stub, payload_text):
    start = time.perf_counter()
    try:
        request = multiply_pb2.ChatRequest(message=payload_text)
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
def run_rest_benchmark(total_requests, workers, payload_text):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        request_results = list(
            executor.map(lambda _: rest_request(payload_text), range(total_requests))
        )

    return calculate_metrics(request_results, time.perf_counter() - start)


def run_grpc_benchmark(stub, total_requests, workers, payload_text):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        request_results = list(
            executor.map(
                lambda _: grpc_request(stub, payload_text), range(total_requests)
            )
        )

    return calculate_metrics(request_results, time.perf_counter() - start)


def warmup(stub, workers):
    # Warm up using a small 1KB baseline payload string
    warmup_text = "x" * 1024
    warmup_count = min(WARMUP_REQUESTS, workers)
    print(f"Warmup: Running baseline system checks ({warmup_count} requests)...")
    run_rest_benchmark(warmup_count, workers, warmup_text)
    run_grpc_benchmark(stub, warmup_count, workers, warmup_text)


TEST_COMBINATIONS = [
    {"label": "Low_Req_Low_Resp", "req_kb": 2, "resp_kb": 2},
    {"label": "Low_Req_High_Resp", "req_kb": 2, "resp_kb": 500},
    {"label": "High_Req_Low_Resp", "req_kb": 500, "resp_kb": 2},
    {"label": "High_Req_High_Resp", "req_kb": 500, "resp_kb": 500},
]


def run_benchmarks(worker_counts, payload_sizes, repeats):
    channel = grpc.insecure_channel(GRPC_TARGET)
    stub = multiply_pb2_grpc.ChatBotStub(channel)

    warmup(stub, max(worker_counts))

    rows = []

    # Outer Matrix Loop 1: Iterate over each targeted payload dimension
    # for size_kb in payload_sizes:
    #     # Generate dummy text string matching targeted KB weight
    #     # 1 character in Python ~ 1 byte, so size_kb * 1024 creates precise mock blocks
    #     mock_payload_text = "x" * (size_kb * 1024)

    for combo in TEST_COMBINATIONS:
        # Build structured protocol payload string: "xxxxxx...xxxx:500"
        mock_payload_text = ("x" * (combo["req_kb"] * 1024)) + f":{combo['resp_kb']}"

        # Outer Matrix Loop 2: Iterate over targeted worker loads
        for workers_count in worker_counts:
            for repeat in range(1, repeats + 1):
                print(
                    f"Executing Matrix -> Payload: {size_kb}KB | "
                    f"Concurrency: {workers_count} Workers | Run {repeat}/{repeats}"
                )

                protocol_order = ["REST", "gRPC"]
                if repeat % 2 == 0:
                    protocol_order.reverse()

                for protocol in protocol_order:
                    if protocol == "REST":
                        metrics = run_rest_benchmark(
                            FIXED_REQUESTS_PER_TEST, workers_count, mock_payload_text
                        )
                    else:
                        metrics = run_grpc_benchmark(
                            stub,
                            FIXED_REQUESTS_PER_TEST,
                            workers_count,
                            mock_payload_text,
                        )

                    rows.append(
                        {
                            "protocol": protocol,
                            "payload_kb": size_kb,
                            "workers": workers_count,
                            "requests": FIXED_REQUESTS_PER_TEST,
                            "repeat": repeat,
                            **metrics,
                        }
                    )

    channel.close()
    return pd.DataFrame(rows)


# --- Matrix Data Processing & Aggregation ---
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
        raw_df.groupby(["payload_kb", "workers", "protocol"], as_index=False)[
            metric_columns
        ]
        .median()
        .sort_values(["payload_kb", "workers", "protocol"])
    )

    rest = summary[summary["protocol"] == "REST"].set_index(["payload_kb", "workers"])
    grpc_df = summary[summary["protocol"] == "gRPC"].set_index(
        ["payload_kb", "workers"]
    )

    comparison = pd.DataFrame(index=rest.index)
    comparison["rest_avg_latency"] = rest["avg_latency"]
    comparison["grpc_avg_latency"] = grpc_df["avg_latency"]
    comparison["rest_throughput"] = rest["throughput"]
    comparison["grpc_throughput"] = grpc_df["throughput"]
    comparison["rest_p95_latency"] = rest["p95_latency"]
    comparison["grpc_p95_latency"] = grpc_df["p95_latency"]
    comparison["rest_success_rate"] = rest["success_rate"]
    comparison["grpc_success_rate"] = grpc_df["success_rate"]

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


# --- Specialized Multivariable Visualization Layer ---
def save_payload_comparison_charts(summary_df):
    """
    Generates structured charts grouping performance directly by payload size
    so you can visually evaluate how JSON serialization trails Protobuf serialization.
    """
    unique_payloads = sorted(summary_df["payload_kb"].unique())

    # Chart 1: Throughput Comparison Matrix
    fig, axes = plt.subplots(1, len(unique_payloads), figsize=(18, 5), sharey=False)
    if len(unique_payloads) == 1:
        axes = [axes]

    for idx, size in enumerate(unique_payloads):
        sub_df = summary_df[summary_df["payload_kb"] == size]
        axes[idx].plot(
            sub_df["workers"],
            sub_df["rest_throughput"],
            marker="o",
            linewidth=2,
            label="REST (JSON)",
        )
        axes[idx].plot(
            sub_df["workers"],
            sub_df["grpc_throughput"],
            marker="s",
            linewidth=2,
            label="gRPC (Protobuf)",
        )
        axes[idx].set_title(f"Payload Size: {size} KB")
        axes[idx].set_xlabel("Concurrency (Workers)")
        axes[idx].grid(True, alpha=0.3)
        if idx == 0:
            axes[idx].set_ylabel("Requests Per Second (RPS)")
            axes[idx].legend()

    fig.suptitle(
        "Throughput Scaling: REST vs gRPC by Payload Volume",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "matrix_throughput.png", dpi=180)
    plt.close()

    # Chart 2: P95 Latency Matrix
    fig, axes = plt.subplots(1, len(unique_payloads), figsize=(18, 5), sharey=False)
    if len(unique_payloads) == 1:
        axes = [axes]

    for idx, size in enumerate(unique_payloads):
        sub_df = summary_df[summary_df["payload_kb"] == size]
        axes[idx].plot(
            sub_df["workers"],
            sub_df["rest_p95_latency"],
            marker="o",
            linewidth=2,
            color="red",
            label="REST",
        )
        axes[idx].plot(
            sub_df["workers"],
            sub_df["grpc_p95_latency"],
            marker="s",
            linewidth=2,
            color="green",
            label="gRPC",
        )
        axes[idx].set_title(f"Payload Size: {size} KB")
        axes[idx].set_xlabel("Concurrency (Workers)")
        axes[idx].grid(True, alpha=0.3)
        if idx == 0:
            axes[idx].set_ylabel("P95 Latency (Seconds)")
            axes[idx].legend()

    fig.suptitle(
        "Tail Latency (P95) Degradation Across Payload Weights",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "matrix_p95_latency.png", dpi=180)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multidimensional payload and concurrency benchmarks."
    )
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=WORKER_COUNTS,
        help="Space separated worker counts to benchmark, e.g., --workers 50 100 250",
    )
    parser.add_argument(
        "--payloads",
        type=int,
        nargs="+",
        default=PAYLOAD_SIZES_KB,
        help="Space separated payload sizes in KB to test, e.g., --payloads 2 50 500",
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    return parser.parse_args()


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Beginning Cross-Protocol Payload Serialization Benchmark...")
    raw_df = run_benchmarks(args.workers, args.payloads, args.repeats)
    summary_df = build_summary(raw_df)

    raw_df.to_csv(RAW_RESULTS_PATH, index=False)
    summary_df.to_csv(SUMMARY_RESULTS_PATH, index=False)

    # Generate multivariable plots
    save_payload_comparison_charts(summary_df)

    print("\n--- FINAL SCALING MATRIX RESULT ---")
    print(
        summary_df[
            [
                "payload_kb",
                "workers",
                "throughput_gain",
                "p95_latency_reduction_percent",
                "rest_success_rate",
                "grpc_success_rate",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print(f"\nMatrix profiling complete. Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
