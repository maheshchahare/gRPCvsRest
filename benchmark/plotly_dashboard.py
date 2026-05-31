import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "matrix_benchmark_report"
DEFAULT_INPUT_CSV = REPORT_DIR / "combined_summary_results.csv"
FALLBACK_INPUT_CSV = REPORT_DIR / "matrix_summary_results.csv"
DEFAULT_OUTPUT_HTML = REPORT_DIR / "dashboard.html"

METRICS = {
    "total_time": "Total Time (sec)",
    "avg_latency": "Average Latency (sec)",
    "throughput": "Throughput (requests/sec)",
    "p95_latency": "P95 Latency (sec)",
    "success_rate": "Success Rate (%)",
    "error_rate": "Error Rate (%)",
}

MODE_LABELS = {
    "concurrency": "Fixed requests, vary workers",
    "requests": "Fixed workers, vary requests",
    "stress": "Stress mode",
}

PROTOCOL_STYLES = {
    "REST": {"color": "#2563eb", "symbol": "circle"},
    "gRPC": {"color": "#ea580c", "symbol": "square"},
}


def load_results(input_csv):
    path = Path(input_csv)
    if not path.exists() and path == DEFAULT_INPUT_CSV and FALLBACK_INPUT_CSV.exists():
        path = FALLBACK_INPUT_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run combination.py first or pass --input-csv."
        )

    df = normalize_results(pd.read_csv(path))
    required_columns = {
        "scenario_label",
        "req_kb",
        "resp_kb",
        "workers",
        "requests",
        "protocol",
        "benchmark_mode",
        *METRICS.keys(),
    }
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Input CSV is missing columns: {', '.join(missing_columns)}")

    return df


def normalize_results(df):
    if "benchmark_mode" not in df.columns:
        df = df.copy()
        df["benchmark_mode"] = "current"
        df["benchmark_mode_label"] = "Current results"

    if "benchmark_mode_label" not in df.columns:
        df = df.copy()
        df["benchmark_mode_label"] = (
            df["benchmark_mode"].map(MODE_LABELS).fillna(df["benchmark_mode"])
        )

    if "requests" not in df.columns:
        df = df.copy()
        df["requests"] = 1000

    if {"protocol", *METRICS.keys()}.issubset(df.columns):
        return df

    id_columns = [
        "scenario_label",
        "short_label",
        "benchmark_mode",
        "benchmark_mode_label",
        "profile_key",
        "req_kb",
        "resp_kb",
        "workers",
        "requests",
    ]
    available_id_columns = [column for column in id_columns if column in df.columns]
    normalized_rows = []

    for _index, row in df.iterrows():
        for protocol, prefix in [("REST", "rest"), ("gRPC", "grpc")]:
            normalized_row = {column: row[column] for column in available_id_columns}
            normalized_row["protocol"] = protocol

            for metric in METRICS:
                source_column = f"{prefix}_{metric}"
                if source_column not in df.columns:
                    raise ValueError(
                        f"Input CSV is missing both '{metric}' and '{source_column}'."
                    )
                normalized_row[metric] = row[source_column]

            normalized_rows.append(normalized_row)

    return pd.DataFrame(normalized_rows)


def subplot_shape(scenario_count):
    cols = min(2, scenario_count)
    rows = (scenario_count + cols - 1) // cols
    return rows, cols


def scenario_title(scenario_df):
    first_row = scenario_df.iloc[0]
    return (
        f"{first_row['scenario_label']}<br>"
        f"request={first_row['req_kb']}KB, response={first_row['resp_kb']}KB"
    )


def x_axis_for_mode(mode):
    if mode in ["requests", "stress"]:
        return "requests", "Total requests"
    return "workers", "Concurrent workers"


def add_dashboard_traces(fig, df, scenarios, mode, metric, visible, cols):
    mode_df = df[df["benchmark_mode"] == mode]
    x_column, _x_label = x_axis_for_mode(mode)

    for scenario_index, scenario in enumerate(scenarios):
        scenario_df = mode_df[mode_df["scenario_label"] == scenario]
        row = (scenario_index // cols) + 1
        col = (scenario_index % cols) + 1

        for protocol in ["REST", "gRPC"]:
            protocol_df = scenario_df[scenario_df["protocol"] == protocol].sort_values(
                x_column
            )
            if protocol_df.empty:
                continue

            style = PROTOCOL_STYLES[protocol]
            fig.add_trace(
                go.Scatter(
                    x=protocol_df[x_column],
                    y=protocol_df[metric],
                    mode="lines+markers",
                    name=protocol,
                    legendgroup=protocol,
                    showlegend=scenario_index == 0,
                    visible=visible,
                    line={"color": style["color"], "width": 3},
                    marker={"symbol": style["symbol"], "size": 9},
                    customdata=protocol_df[
                        [
                            "scenario_label",
                            "req_kb",
                            "resp_kb",
                            "workers",
                            "requests",
                            "protocol",
                        ]
                    ],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Protocol: %{customdata[5]}<br>"
                        "Request payload: %{customdata[1]}KB<br>"
                        "Response payload: %{customdata[2]}KB<br>"
                        "Workers: %{customdata[3]}<br>"
                        "Requests: %{customdata[4]}<br>"
                        f"{METRICS[metric]}: "
                        "%{y:.4f}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )


def build_dashboard(df):
    scenarios = list(df["scenario_label"].drop_duplicates())
    modes = list(df["benchmark_mode"].drop_duplicates())
    rows, cols = subplot_shape(len(scenarios))
    subplot_titles = [
        scenario_title(df[df["scenario_label"] == scenario]) for scenario in scenarios
    ]

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.08,
        vertical_spacing=0.16,
    )

    trace_blocks = []
    for mode_index, mode in enumerate(modes):
        for metric_index, metric in enumerate(METRICS):
            before_count = len(fig.data)
            add_dashboard_traces(
                fig,
                df,
                scenarios,
                mode,
                metric,
                visible=mode_index == 0 and metric_index == 0,
                cols=cols,
            )
            trace_blocks.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "start": before_count,
                    "end": len(fig.data),
                }
            )

    buttons = []
    total_traces = len(fig.data)
    for block in trace_blocks:
        visible = [False] * total_traces
        for trace_index in range(block["start"], block["end"]):
            visible[trace_index] = True

        mode = block["mode"]
        metric = block["metric"]
        mode_label = (
            df[df["benchmark_mode"] == mode]["benchmark_mode_label"].iloc[0]
            if "benchmark_mode_label" in df.columns
            else MODE_LABELS.get(mode, mode)
        )
        _x_column, x_label = x_axis_for_mode(mode)

        buttons.append(
            {
                "label": f"{mode_label} | {METRICS[metric]}",
                "method": "update",
                "args": [
                    {"visible": visible},
                    {
                        "title": (
                            "REST vs gRPC Benchmark Dashboard - "
                            f"{mode_label} - {METRICS[metric]}"
                        ),
                        "xaxis_title": x_label,
                    },
                ],
            }
        )

    first_mode = modes[0]
    first_mode_label = df[df["benchmark_mode"] == first_mode][
        "benchmark_mode_label"
    ].iloc[0]
    _first_x_column, first_x_label = x_axis_for_mode(first_mode)

    fig.update_layout(
        title=(
            "REST vs gRPC Benchmark Dashboard - "
            f"{first_mode_label} - {METRICS['total_time']}"
        ),
        template="plotly_white",
        height=max(760, rows * 430),
        hovermode="closest",
        legend_title="Protocol",
        margin={"t": 150, "r": 40, "b": 60, "l": 70},
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0,
                "xanchor": "left",
                "y": 1.14,
                "yanchor": "top",
            }
        ],
        annotations=[
            *fig.layout.annotations,
            {
                "text": "Benchmark view",
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": 1.21,
                "showarrow": False,
                "font": {"size": 13, "color": "#374151"},
            },
        ],
    )
    fig.update_xaxes(title_text=first_x_label, showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


def build_dashboard(df):
    scenarios = list(df["scenario_label"].drop_duplicates())
    modes = list(df["benchmark_mode"].drop_duplicates())
    rows, cols = subplot_shape(len(scenarios))
    subplot_titles = [
        scenario_title(df[df["scenario_label"] == scenario]) for scenario in scenarios
    ]

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.08,
        vertical_spacing=0.16,
    )

    trace_blocks = []
    for mode_index, mode in enumerate(modes):
        for metric_index, metric in enumerate(METRICS):
            before_count = len(fig.data)
            add_dashboard_traces(
                fig,
                df,
                scenarios,
                mode,
                metric,
                visible=mode_index == 0 and metric_index == 0,
                cols=cols,
            )
            trace_blocks.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "start": before_count,
                    "end": len(fig.data),
                }
            )

    buttons = []
    total_traces = len(fig.data)
    for block in trace_blocks:
        visible = [False] * total_traces
        for trace_index in range(block["start"], block["end"]):
            visible[trace_index] = True

        mode = block["mode"]
        metric = block["metric"]
        mode_label = (
            df[df["benchmark_mode"] == mode]["benchmark_mode_label"].iloc[0]
            if "benchmark_mode_label" in df.columns
            else MODE_LABELS.get(mode, mode)
        )
        _x_column, x_label = x_axis_for_mode(mode)

        # Build an assignment dictionary to update the X-axis label for ALL subplots
        layout_update = {
            "title": (
                f"REST vs gRPC Benchmark Dashboard - {mode_label} - {METRICS[metric]}"
            )
        }

        # Explicitly assign the correct x_label to every potential subplot X-axis
        for r in range(1, rows + 1):
            for c in range(1, cols + 1):
                axis_id = "" if (r == 1 and c == 1) else f"{cols * (r - 1) + c}"
                layout_update[f"xaxis{axis_id}.title.text"] = x_label

        buttons.append(
            {
                "label": f"{mode_label} | {METRICS[metric]}",
                "method": "update",
                "args": [
                    {"visible": visible},
                    layout_update,
                ],
            }
        )

    first_mode = modes[0]
    first_mode_label = df[df["benchmark_mode"] == first_mode][
        "benchmark_mode_label"
    ].iloc[0]
    _first_x_column, first_x_label = x_axis_for_mode(first_mode)

    fig.update_layout(
        title=(
            "REST vs gRPC Benchmark Dashboard - "
            f"{first_mode_label} - {METRICS['total_time']}"
        ),
        template="plotly_white",
        height=max(760, rows * 430),
        hovermode="closest",
        legend_title="Protocol",
        margin={"t": 150, "r": 40, "b": 60, "l": 70},
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0,
                "xanchor": "left",
                "y": 1.14,
                "yanchor": "top",
            }
        ],
        annotations=[
            *fig.layout.annotations,
            {
                "text": "Benchmark view",
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": 1.21,
                "showarrow": False,
                "font": {"size": 13, "color": "#374151"},
            },
        ],
    )
    fig.update_xaxes(title_text=first_x_label, showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a local interactive Plotly dashboard for benchmark results."
    )
    parser.add_argument("--input-csv", default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-html", default=DEFAULT_OUTPUT_HTML)
    parser.add_argument(
        "--cdn",
        action="store_true",
        help="Load Plotly JS from CDN instead of embedding it in the HTML.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    df = load_results(args.input_csv)
    fig = build_dashboard(df)

    output_path = Path(args.output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs="cdn" if args.cdn else True)

    print(f"Dashboard saved: {output_path}")


if __name__ == "__main__":
    main()
