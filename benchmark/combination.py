import argparse
import json
import math
import threading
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


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "matrix_benchmark_report"
RAW_RESULTS_PATH = OUTPUT_DIR / "matrix_raw_results.csv"
SUMMARY_RESULTS_PATH = OUTPUT_DIR / "matrix_summary_results.csv"
COMBINED_RAW_RESULTS_PATH = OUTPUT_DIR / "combined_raw_results.csv"
COMBINED_SUMMARY_RESULTS_PATH = OUTPUT_DIR / "combined_summary_results.csv"

WORKER_COUNTS = [10, 50, 100]
REQUEST_COUNTS = [1000]
DEFAULT_FIXED_WORKERS = 50
DEFAULT_REPEATS = 1
WARMUP_REQUESTS = 20

LOW_REQUEST_KB = 2
HIGH_REQUEST_KB = 100
LOW_RESPONSE_KB = 2
HIGH_RESPONSE_KB = 100
MAX_RESPONSE_KB = 500

REST_URL = "http://localhost:8000/chat"
GRPC_TARGET = "localhost:50051"
REQUEST_TIMEOUT_SECONDS = 30
HTTP_POOL_SIZE = 100

METRIC_COLUMNS = [
    "total_time",
    "avg_latency",
    "throughput",
    "p95_latency",
    "success_rate",
    "error_rate",
]

MODE_LABELS = {
    "concurrency": "Fixed requests, vary workers",
    "requests": "Fixed workers, vary requests",
    "stress": "Stress mode",
}

thread_local = threading.local()


def get_session():
    session = getattr(thread_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=HTTP_POOL_SIZE,
            pool_maxsize=HTTP_POOL_SIZE,
            pool_block=True,
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        thread_local.session = session

    return session


def build_synthetic_scenarios(low_req_kb, high_req_kb, low_resp_kb, high_resp_kb):
    return [
        {
            "label": "Low request / low response",
            "short_label": "Low Req\nLow Resp",
            "req_kb": low_req_kb,
            "resp_kb": low_resp_kb,
        },
        {
            "label": "Low request / high response",
            "short_label": "Low Req\nHigh Resp",
            "req_kb": low_req_kb,
            "resp_kb": high_resp_kb,
        },
        {
            "label": "High request / low response",
            "short_label": "High Req\nLow Resp",
            "req_kb": high_req_kb,
            "resp_kb": low_resp_kb,
        },
        {
            "label": "High request / high response",
            "short_label": "High Req\nHigh Resp",
            "req_kb": high_req_kb,
            "resp_kb": high_resp_kb,
        },
    ]


def build_business_scenarios():
    return [
        {
            "label": "Typical chat turn",
            "short_label": "Typical\nChat",
            "req_kb": 2,
            "resp_kb": 4,
        },
        {
            "label": "Long prompt answer",
            "short_label": "Long Prompt\nAnswer",
            "req_kb": 25,
            "resp_kb": 25,
        },
        {
            "label": "Document summary",
            "short_label": "Document\nSummary",
            "req_kb": 100,
            "resp_kb": 50,
        },
        {
            "label": "Large context response",
            "short_label": "Large Context\nResponse",
            "req_kb": 100,
            "resp_kb": 100,
        },
    ]


def load_scenarios_from_file(path):
    scenario_path = Path(path)
    if scenario_path.suffix.lower() == ".json":
        scenarios = json.loads(scenario_path.read_text(encoding="utf-8"))
    elif scenario_path.suffix.lower() == ".csv":
        scenarios = pd.read_csv(scenario_path).to_dict("records")
    else:
        raise ValueError("--scenario-file must be a .json or .csv file")

    normalized = []
    for index, scenario in enumerate(scenarios, start=1):
        label = str(scenario.get("label", f"Scenario {index}"))
        short_label = str(scenario.get("short_label", label.replace(" / ", "\n")))
        normalized.append(
            {
                "label": label,
                "short_label": short_label,
                "req_kb": int(scenario["req_kb"]),
                "resp_kb": int(scenario["resp_kb"]),
            }
        )

    return normalized


def build_payload(req_kb, resp_kb):
    response_kb = min(max(resp_kb, 1), MAX_RESPONSE_KB)
    metadata = f":{response_kb}"
    target_bytes = req_kb * 1024
    payload_bytes = max(0, target_bytes - len(metadata.encode("utf-8")))
    return ("x" * payload_bytes) + metadata


def rest_request(payload_text):
    start = time.perf_counter()

    try:
        response = get_session().post(
            REST_URL,
            json={"message": payload_text},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        _body = response.text
        latency = time.perf_counter() - start
        return latency, response.status_code == 200
    except Exception:
        return None, False


def grpc_request(stub, payload_text):
    start = time.perf_counter()

    try:
        request = multiply_pb2.ChatRequest(message=payload_text)
        responses = stub.Chat(request, timeout=REQUEST_TIMEOUT_SECONDS)

        for _response in responses:
            pass

        latency = time.perf_counter() - start
        return latency, True
    except Exception:
        return None, False


def calculate_metrics(request_results, total_time):
    successful_latencies = [
        latency
        for latency, success in request_results
        if success and latency is not None
    ]
    success_count = len(successful_latencies)
    failure_count = len(request_results) - success_count
    success_rate = (success_count / len(request_results)) * 100 if request_results else 0
    error_rate = (failure_count / len(request_results)) * 100 if request_results else 0

    if success_count == 0:
        return {
            "total_time": total_time,
            "avg_latency": math.nan,
            "throughput": 0,
            "p95_latency": math.nan,
            "success_rate": success_rate,
            "error_rate": error_rate,
        }

    return {
        "total_time": total_time,
        "avg_latency": float(np.mean(successful_latencies)),
        "throughput": success_count / total_time if total_time > 0 else 0,
        "p95_latency": float(np.percentile(successful_latencies, 95)),
        "success_rate": success_rate,
        "error_rate": error_rate,
    }


def run_protocol(protocol, stub, payload_text, total_requests, workers):
    print(f"  {protocol}: starting {total_requests} requests with {workers} workers")
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        if protocol == "REST":
            request_results = list(
                executor.map(lambda _: rest_request(payload_text), range(total_requests))
            )
        else:
            request_results = list(
                executor.map(
                    lambda _: grpc_request(stub, payload_text), range(total_requests)
                )
            )

    elapsed = time.perf_counter() - start
    metrics = calculate_metrics(request_results, elapsed)
    print(
        f"  {protocol}: done in {elapsed:.2f}s, "
        f"success={metrics['success_rate']:.1f}%, "
        f"error={metrics['error_rate']:.1f}%, "
        f"rps={metrics['throughput']:.2f}, "
        f"p95={metrics['p95_latency']:.4f}s"
    )
    return metrics


def warmup(stub, workers):
    warmup_count = min(WARMUP_REQUESTS, workers)
    payload_text = build_payload(LOW_REQUEST_KB, LOW_RESPONSE_KB)

    print(f"Warmup: {warmup_count} requests per protocol with {workers} workers")
    run_protocol("REST", stub, payload_text, warmup_count, workers)
    run_protocol("gRPC", stub, payload_text, warmup_count, workers)


def build_load_plan(mode, worker_counts, request_counts, fixed_workers):
    if mode == "concurrency":
        return [(workers, request_counts[0]) for workers in worker_counts]
    if mode == "requests":
        return [(fixed_workers, requests) for requests in request_counts]
    if mode == "stress":
        if len(worker_counts) != len(request_counts):
            raise ValueError(
                "stress mode requires --workers and --requests to have the same length"
            )
        return list(zip(worker_counts, request_counts))

    raise ValueError(f"Unsupported benchmark mode: {mode}")


def run_benchmarks(scenarios, load_plan, repeats, benchmark_mode, profile_key):
    channel = grpc.insecure_channel(GRPC_TARGET)
    stub = multiply_pb2_grpc.ChatBotStub(channel)

    warmup(stub, min(max(workers for workers, _requests in load_plan), HTTP_POOL_SIZE))
    rows = []

    for scenario in scenarios:
        payload_text = build_payload(scenario["req_kb"], scenario["resp_kb"])

        for workers_count, requests_count in load_plan:
            for repeat in range(1, repeats + 1):
                print(
                    "\n"
                    f"Scenario: {scenario['label']} "
                    f"(request={scenario['req_kb']}KB, response={scenario['resp_kb']}KB), "
                    f"workers={workers_count}, requests={requests_count}, "
                    f"run={repeat}/{repeats}"
                )

                protocol_order = ["REST", "gRPC"]
                if repeat % 2 == 0:
                    protocol_order.reverse()

                for protocol in protocol_order:
                    metrics = run_protocol(
                        protocol,
                        stub,
                        payload_text,
                        requests_count,
                        workers_count,
                    )
                    rows.append(
                        {
                            "scenario_label": scenario["label"],
                            "short_label": scenario["short_label"],
                            "benchmark_mode": benchmark_mode,
                            "benchmark_mode_label": MODE_LABELS[benchmark_mode],
                            "profile_key": profile_key,
                            "req_kb": scenario["req_kb"],
                            "resp_kb": scenario["resp_kb"],
                            "workers": workers_count,
                            "requests": requests_count,
                            "protocol": protocol,
                            "repeat": repeat,
                            **metrics,
                        }
                    )

    channel.close()
    return pd.DataFrame(rows)


def build_summary(raw_df):
    return (
        raw_df.groupby(
            [
                "scenario_label",
                "short_label",
                "benchmark_mode",
                "benchmark_mode_label",
                "profile_key",
                "req_kb",
                "resp_kb",
                "workers",
                "requests",
                "protocol",
            ],
            as_index=False,
        )[METRIC_COLUMNS]
        .median()
        .sort_values(["req_kb", "resp_kb", "requests", "workers", "protocol"])
    )


def update_combined_results(current_df, combined_path, key_columns):
    if combined_path.exists():
        combined_df = pd.read_csv(combined_path)
        if all(column in combined_df.columns for column in key_columns):
            current_keys = current_df[key_columns].drop_duplicates()
            combined_df = combined_df.merge(
                current_keys.assign(_replace=True),
                on=key_columns,
                how="left",
            )
            combined_df = combined_df[combined_df["_replace"].isna()].drop(
                columns=["_replace"]
            )
            combined_df = pd.concat([combined_df, current_df], ignore_index=True)
        else:
            combined_df = current_df
    else:
        combined_df = current_df

    combined_df.to_csv(combined_path, index=False)
    return combined_df


def chart_grid(count):
    cols = min(2, count)
    rows = math.ceil(count / cols)
    return rows, cols


def plot_protocol_lines(ax, sub_df, metric, ylabel, x_column, x_label):
    for protocol, color, marker in [
        ("REST", "#2563eb", "o"),
        ("gRPC", "#ea580c", "s"),
    ]:
        protocol_df = sub_df[sub_df["protocol"] == protocol]
        protocol_df = protocol_df.sort_values(x_column)
        ax.plot(
            protocol_df[x_column],
            protocol_df[metric],
            marker=marker,
            linewidth=2.2,
            color=color,
            label=protocol,
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def save_metric_chart(
    summary_df, scenarios, metric, ylabel, title, filename, x_column, x_label
):
    rows, cols = chart_grid(len(scenarios))
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.5 * rows), sharex=True)
    axes = np.atleast_1d(axes).flatten()

    for index, scenario in enumerate(scenarios):
        sub_df = summary_df[summary_df["scenario_label"] == scenario["label"]]
        plot_protocol_lines(axes[index], sub_df, metric, ylabel, x_column, x_label)
        axes[index].set_title(
            f"{scenario['label']}\nrequest={scenario['req_kb']}KB, response={scenario['resp_kb']}KB"
        )
        if index == 0:
            axes[index].legend()

    for extra_axis in axes[len(scenarios) :]:
        extra_axis.axis("off")

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def save_metric_charts(summary_df, scenarios, x_column, x_label):
    chart_specs = [
        ("total_time", "Seconds", "Total Time by Scenario", "total_time.png"),
        ("avg_latency", "Seconds", "Average Latency by Scenario", "avg_latency.png"),
        ("throughput", "Requests per second", "Throughput by Scenario", "throughput.png"),
        ("p95_latency", "Seconds", "P95 Latency by Scenario", "p95_latency.png"),
        ("success_rate", "Percent", "Success Rate by Scenario", "success_rate.png"),
        ("error_rate", "Percent", "Error Rate by Scenario", "error_rate.png"),
    ]

    for metric, ylabel, title, filename in chart_specs:
        save_metric_chart(
            summary_df, scenarios, metric, ylabel, title, filename, x_column, x_label
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a clean REST vs gRPC scenario benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=["concurrency", "requests", "stress"],
        default="concurrency",
        help=(
            "concurrency: fixed requests, vary workers; "
            "requests: fixed workers, vary requests; "
            "stress: test every workers x requests pair"
        ),
    )
    parser.add_argument("--workers", type=int, nargs="+", default=WORKER_COUNTS)
    parser.add_argument("--requests", type=int, nargs="+", default=REQUEST_COUNTS)
    parser.add_argument("--fixed-workers", type=int, default=DEFAULT_FIXED_WORKERS)
    parser.add_argument(
        "--no-combined-update",
        action="store_true",
        help="Do not update combined CSVs used by the Plotly dashboard.",
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--profile",
        choices=["synthetic", "business"],
        default="synthetic",
        help="synthetic tests protocol extremes; business uses realistic chatbot-like sizes.",
    )
    parser.add_argument(
        "--scenario-file",
        help="Optional JSON/CSV with columns: label, short_label, req_kb, resp_kb.",
    )
    parser.add_argument("--low-request-kb", type=int, default=LOW_REQUEST_KB)
    parser.add_argument("--high-request-kb", type=int, default=HIGH_REQUEST_KB)
    parser.add_argument("--low-response-kb", type=int, default=LOW_RESPONSE_KB)
    parser.add_argument("--high-response-kb", type=int, default=HIGH_RESPONSE_KB)
    return parser.parse_args()


def validate_args(args):
    if any(requests < 1 for requests in args.requests):
        raise ValueError("--requests values must be at least 1")
    if args.fixed_workers < 1:
        raise ValueError("--fixed-workers must be at least 1")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if any(worker < 1 for worker in args.workers):
        raise ValueError("--workers values must be at least 1")
    for name in [
        "low_request_kb",
        "high_request_kb",
        "low_response_kb",
        "high_response_kb",
    ]:
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1")
    if args.high_response_kb > MAX_RESPONSE_KB:
        raise ValueError(f"--high-response-kb cannot exceed {MAX_RESPONSE_KB}")


def select_scenarios(args):
    if args.scenario_file:
        scenarios = load_scenarios_from_file(args.scenario_file)
    elif args.profile == "business":
        scenarios = build_business_scenarios()
    else:
        scenarios = build_synthetic_scenarios(
            args.low_request_kb,
            args.high_request_kb,
            args.low_response_kb,
            args.high_response_kb,
        )

    for scenario in scenarios:
        if scenario["req_kb"] < 1 or scenario["resp_kb"] < 1:
            raise ValueError("Scenario req_kb and resp_kb must be at least 1")
        if scenario["resp_kb"] > MAX_RESPONSE_KB:
            raise ValueError(
                f"Scenario '{scenario['label']}' resp_kb exceeds {MAX_RESPONSE_KB}"
            )

    return scenarios


def main():
    args = parse_args()
    validate_args(args)
    OUTPUT_DIR.mkdir(exist_ok=True)

    scenarios = select_scenarios(args)
    profile_key = str(args.scenario_file) if args.scenario_file else args.profile
    load_plan = build_load_plan(
        args.mode,
        args.workers,
        args.requests,
        args.fixed_workers,
    )
    x_column = "requests" if args.mode in ["requests", "stress"] else "workers"
    x_label = (
        "Total requests"
        if args.mode in ["requests", "stress"]
        else "Concurrent workers"
    )

    print("Starting clean REST vs gRPC benchmark")
    print(f"Profile: {args.profile if not args.scenario_file else args.scenario_file}")
    print(f"Mode: {args.mode}")
    print(f"Request levels: {args.requests}")
    print(f"Worker levels: {args.workers}")
    if args.mode == "requests":
        print(f"Fixed workers: {args.fixed_workers}")
    print(f"Repeats: {args.repeats}")
    print(
        "Response clamp: "
        f"1KB to {MAX_RESPONSE_KB}KB, same behavior in REST and gRPC services"
    )

    raw_df = run_benchmarks(
        scenarios,
        load_plan,
        args.repeats,
        args.mode,
        profile_key,
    )
    summary_df = build_summary(raw_df)

    raw_df.to_csv(RAW_RESULTS_PATH, index=False)
    summary_df.to_csv(SUMMARY_RESULTS_PATH, index=False)
    if not args.no_combined_update:
        update_combined_results(
            raw_df,
            COMBINED_RAW_RESULTS_PATH,
            ["benchmark_mode", "profile_key"],
        )
        update_combined_results(
            summary_df,
            COMBINED_SUMMARY_RESULTS_PATH,
            ["benchmark_mode", "profile_key"],
        )
    save_metric_charts(summary_df, scenarios, x_column, x_label)

    print("\nFinal benchmark summary")
    print(
        summary_df[
            [
                "scenario_label",
                "requests",
                "workers",
                "protocol",
                *METRIC_COLUMNS,
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nSaved raw results: {RAW_RESULTS_PATH}")
    print(f"Saved summary results: {SUMMARY_RESULTS_PATH}")
    if not args.no_combined_update:
        print(f"Updated combined raw results: {COMBINED_RAW_RESULTS_PATH}")
        print(f"Updated combined summary results: {COMBINED_SUMMARY_RESULTS_PATH}")
    print(f"Saved charts in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
