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
            f"Could not find {path}. Run combination.py first to generate benchmarks."
        )
    print(f"Loading data from: {path}")
    return pd.read_csv(path)


def x_axis_for_mode(mode):
    if mode in ("requests", "stress"):
        return "requests", "Total requests"
    return "workers", "Concurrent workers"


def subplot_shape(num_scenarios):
    if num_scenarios <= 1:
        return 1, 1
    if num_scenarios <= 2:
        return 1, 2
    if num_scenarios <= 3:
        return 1, 3
    if num_scenarios <= 4:
        return 2, 2
    cols = 3
    rows = (num_scenarios + cols - 1) // cols
    return rows, cols


def scenario_title(scenario_df):
    if scenario_df.empty:
        return "Unknown Scenario"
    row = scenario_df.iloc[0]
    return f"Req: {row.get('req_kb', '?')}KB | Resp: {row.get('resp_kb', '?')}KB"


def add_dashboard_traces(fig, df, scenarios, mode, metric, visible, cols):
    x_column, _x_label = x_axis_for_mode(mode)
    mode_df = df[df["benchmark_mode"] == mode]

    for scenario_index, scenario in enumerate(scenarios):
        scen_df = mode_df[mode_df["scenario_label"] == scenario]
        row = (scenario_index // cols) + 1
        col = (scenario_index % cols) + 1

        for protocol in ["REST", "gRPC"]:
            protocol_df = scen_df[scen_df["protocol"] == protocol].sort_values(
                by=x_column
            )
            if protocol_df.empty:
                continue

            style = PROTOCOL_STYLES.get(
                protocol, {"color": "#9ca3af", "symbol": "diamond"}
            )

            # Safe column retrieval: Use columns that definitely exist in METRIC_COLUMNS
            customdata = protocol_df[
                [
                    "total_time",
                    "avg_latency",
                    "p95_latency",
                    "throughput",
                    "success_rate",
                    "error_rate",
                ]
            ]

            hovertemplate = (
                f"<b>Protocol: {protocol}</b><br>"
                f"{x_column.capitalize()}: %{{x}}<br>"
                f"Value: %{{y:.4f}}<br>"
                "<extra>"
                "Total Time: %{customdata[0]:.2f}s<br>"
                "Avg Latency: %{customdata[1]:.4f}s<br>"
                "P95 Latency: %{customdata[2]:.4f}s<br>"
                "Throughput: %{customdata[3]:.1f} req/s<br>"
                "Success Rate: %{customdata[4]:.1f}%<br>"
                "Error Rate: %{customdata[5]:.1f}%"
                "</extra>"
            )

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
                    meta={"mode": mode, "metric": metric},
                    customdata=customdata,
                    hovertemplate=hovertemplate,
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

    # Populate subplot grids with all variations
    for mode_index, mode in enumerate(modes):
        for metric_index, metric in enumerate(METRICS):
            add_dashboard_traces(
                fig,
                df,
                scenarios,
                mode,
                metric,
                visible=mode_index == 0 and metric_index == 0,
                cols=cols,
            )

    first_mode = modes[0]
    _first_x_column, first_x_label = x_axis_for_mode(first_mode)

    fig.update_layout(
        title={
            "text": "REST vs gRPC Streaming Benchmark Performance Dashboard",
            "y": 0.96,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        template="plotly_white",
        height=max(760, rows * 430),
        hovermode="closest",
        legend_title="Protocol",
        margin={"t": 100, "r": 40, "b": 60, "l": 70},
    )
    fig.update_xaxes(title_text=first_x_label, showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a local interactive dual-dropdown HTML dashboard for benchmark results."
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

    # Dynamically extract and build standard HTML select items from df parameters
    modes_info = (
        df[["benchmark_mode", "benchmark_mode_label"]]
        .drop_duplicates()
        .to_dict("records")
    )
    mode_options = "".join(
        [
            f'<option value="{m["benchmark_mode"]}">{m["benchmark_mode_label"]}</option>'
            for m in modes_info
        ]
    )
    metric_options = "".join(
        [f'<option value="{k}">{v}</option>' for k, v in METRICS.items()]
    )

    # Generate core Plotly div/js object bundle component
    plotly_html = fig.to_html(
        full_html=False, include_plotlyjs="cdn" if args.cdn else True
    )

    # Assemble wrapper template incorporating standard dual drop-down filters
    full_html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>REST vs gRPC Benchmark Dashboard</title>
    <style>
        body {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            margin: 25px;
            background-color: #f9fafb;
            color: #111827;
        }}
        .header-panel {{
            margin-bottom: 20px;
        }}
        .filter-panel {{
            display: flex;
            gap: 24px;
            background: #ffffff;
            padding: 16px 24px;
            border-radius: 8px;
            border: 1px solid #e5e7eb;
            box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        }}
        .filter-group {{
            display: flex;
            flex-direction: column;
            gap: 6px;
        }}
        label {{
            font-size: 11px;
            font-weight: 700;
            color: #4b5563;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        select {{
            padding: 8px 12px;
            font-size: 14px;
            font-weight: 500;
            color: #1f2937;
            background-color: #fff;
            border-radius: 6px;
            border: 1px solid #d1d5db;
            min-width: 280px;
            cursor: pointer;
            outline: none;
            transition: border-color 0.15s ease;
        }}
        select:focus {{
            border-color: #2563eb;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
        }}
        #chart-frame {{
            background: #ffffff;
            padding: 15px;
            border-radius: 8px;
            border: 1px solid #e5e7eb;
            box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        }}
    </style>
</head>
<body>

    <div class="header-panel">
        <div class="filter-panel">
            <div class="filter-group">
                <label for="modeSelect">Benchmark Mode</label>
                <select id="modeSelect" onchange="updateDashboard()">
                    {mode_options}
                </select>
            </div>
            <div class="filter-group">
                <label for="metricSelect">Performance Metric</label>
                <select id="metricSelect" onchange="updateDashboard()">
                    {metric_options}
                </select>
            </div>
        </div>
    </div>

    <div id="chart-frame">
        {plotly_html}
    </div>

    <script>
        function updateDashboard() {{
            // Target the raw active underlying Plotly workspace instance container
            const graphDiv = document.querySelector('.plotly-graph-div');
            if (!graphDiv) return;

            const selectedMode = document.getElementById('modeSelect').value;
            const selectedMetric = document.getElementById('metricSelect').value;

            // Define axis titles map matching selected combination modes
            let xLabel = "Concurrent workers";
            if (selectedMode === "requests" || selectedMode === "stress") {{
                xLabel = "Total requests";
            }}

            // 1. Traverse internal traces array mapping targeted meta values flags
            let legendVisibilityTracker = {{}};
            graphDiv.data.forEach(trace => {{
                if (trace.meta && trace.meta.mode === selectedMode && trace.meta.metric === selectedMetric) {{
                    trace.visible = true;
                    
                    // Maintain pristine synchronization of side legend targets matching visibility
                    if (!legendVisibilityTracker[trace.name]) {{
                        trace.showlegend = true;
                        legendVisibilityTracker[trace.name] = true;
                    }} else {{
                        trace.showlegend = false;
                    }}
                }} else {{
                    trace.visible = false;
                }}
            }});

            // 2. Scan internal dictionary mapping keys to rewrite axis title layouts dynamically
            Object.keys(graphDiv.layout).forEach(key => {{
                if (key.startsWith('xaxis')) {{
                    graphDiv.layout[key].title = graphDiv.layout[key].title || {{}};
                    graphDiv.layout[key].title.text = xLabel;
                }}
            }});

            // 3. Command native Plotly core engine to run optimized workspace mutations render
            Plotly.react(graphDiv, graphDiv.data, graphDiv.layout);
        }}
    </script>

</body>
</html>
"""
    output_path = Path(args.output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(full_html_content, encoding="utf-8")
    print(f"Dashboard generated successfully: {output_path.resolve()}")


if __name__ == "__main__":
    main()
